"""Continuous Batching Scheduler with Dynamic KV Tiering."""

import logging
import threading
from typing import List, Tuple, Dict, Optional
from collections import deque
from flex_kv.engine.sequence import Sequence, SequenceStatus
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool

logger = logging.getLogger(__name__)


class Scheduler:
    """Manages active sequence queues, VRAM page allocations, and tier transitions.

    Thread-safe and guarded against VRAM leaks and out-of-bounds kernel writes.
    """

    def __init__(
        self,
        hot_allocator: BlockAllocator,
        cold_allocator: Optional[BlockAllocator],
        kv_pool: KVPool,
        max_hot_blocks_per_seq: int = 4,
    ):
        self.hot_allocator = hot_allocator
        self.cold_allocator = cold_allocator
        self.kv_pool = kv_pool
        self.max_hot_blocks_per_seq = max_hot_blocks_per_seq

        self.waiting: deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self._lock = threading.RLock()

    def add_sequence(self, seq: Sequence) -> None:
        with self._lock:
            self.waiting.append(seq)

    def schedule(self, tokens_to_generate: int = 1) -> Tuple[List[Sequence], bool]:
        """Schedules the next batch of sequences, allocating and offloading blocks safely."""
        with self._lock:
            # 1. Promote WAITING sequences to RUNNING if hot memory permits
            while self.waiting:
                seq = self.waiting[0]
                needed_blocks = seq.num_blocks

                if self.hot_allocator.num_free_blocks >= needed_blocks:
                    seq = self.waiting.popleft()
                    for _ in range(needed_blocks):
                        block_id = self.hot_allocator.allocate()
                        seq.add_block(block_id, tier="hot")
                    seq.status = SequenceStatus.RUNNING
                    self.running.append(seq)
                else:
                    break

            # 2. Predictive Allocation: Ensure blocks are available for incoming step
            for seq in self.running:
                predicted_total_tokens = seq.total_tokens + tokens_to_generate
                required_blocks = (predicted_total_tokens + seq.block_size - 1) // seq.block_size
                current_allocated_blocks = len(seq.logical_block_table)

                if required_blocks > current_allocated_blocks:
                    blocks_to_add = required_blocks - current_allocated_blocks
                    for _ in range(blocks_to_add):
                        if self.hot_allocator.num_free_blocks > 0:
                            new_block = self.hot_allocator.allocate()
                            seq.add_block(new_block, tier="hot")
                        else:
                            self._compress_oldest_hot_block(seq)
                            if self.hot_allocator.num_free_blocks > 0:
                                new_block = self.hot_allocator.allocate()
                                seq.add_block(new_block, tier="hot")
                            else:
                                raise RuntimeError(
                                    f"OOM: Failed to allocate hot block for sequence {seq.seq_id} "
                                    f"even after compression."
                                )

                self._apply_tiering_policy(seq)

            # 3. Clean up finished sequences
            active_batch = []
            new_running = []
            for seq in self.running:
                if seq.is_finished():
                    self._free_sequence(seq)
                else:
                    active_batch.append(seq)
                    new_running.append(seq)
            self.running = new_running

            is_prefill = any(len(s.output_token_ids) == 0 for s in active_batch)
            return active_batch, is_prefill

    def _apply_tiering_policy(self, seq: Sequence) -> None:
        """Compresses and offloads old hot blocks to the cold tier if limits are exceeded."""
        if self.cold_allocator is None:
            return

        with self._lock:
            all_hot_indices = [
                idx for idx, tier in seq.block_tiers.items() if tier == "hot"
            ]
            active_logical_idx = len(seq.logical_block_table) - 1 if seq.logical_block_table else -1

            # Candidates eligible for demotion (excludes active block)
            eligible_candidates = [
                idx for idx in all_hot_indices if idx != active_logical_idx
            ]

            while len(all_hot_indices) > self.max_hot_blocks_per_seq and eligible_candidates:
                if self.cold_allocator.num_free_blocks == 0:
                    break

                oldest_logical_idx = eligible_candidates.pop(0)
                all_hot_indices.remove(oldest_logical_idx)
                old_hot_physical_id = seq.logical_block_table[oldest_logical_idx]

                cold_physical_id = self.cold_allocator.allocate()
                try:
                    self.kv_pool.quantize_hot_to_cold(
                        hot_block_id=old_hot_physical_id, cold_block_id=cold_physical_id
                    )
                    seq.mark_block_cold(oldest_logical_idx, cold_physical_id)
                    self.hot_allocator.free(old_hot_physical_id)
                except Exception as e:
                    self.cold_allocator.free(cold_physical_id)
                    logger.error(f"Quantization failed during tier offloading: {e}")
                    raise e

    def _compress_oldest_hot_block(self, seq: Sequence) -> None:
        """Evicts oldest hot block to cold storage to free space for incoming tokens."""
        if not self.cold_allocator or self.cold_allocator.num_free_blocks == 0:
            return

        with self._lock:
            active_logical_idx = len(seq.logical_block_table) - 1 if seq.logical_block_table else -1

            for idx, tier in list(seq.block_tiers.items()):
                if tier == "hot" and idx != active_logical_idx:
                    hot_id = seq.logical_block_table[idx]
                    cold_id = self.cold_allocator.allocate()
                    try:
                        self.kv_pool.quantize_hot_to_cold(hot_id, cold_id)
                        seq.mark_block_cold(idx, cold_id)
                        self.hot_allocator.free(hot_id)
                    except Exception as e:
                        self.cold_allocator.free(cold_id)
                        logger.error(f"Quantization failed during block compression: {e}")
                        raise e
                    break

    def _free_sequence(self, seq: Sequence) -> None:
        """Frees all physical blocks mapped to a sequence."""
        with self._lock:
            for logical_idx, tier in list(seq.block_tiers.items()):
                physical_id = seq.logical_block_table[logical_idx]
                if tier == "hot":
                    self.hot_allocator.free(physical_id)
                elif tier == "cold" and self.cold_allocator:
                    self.cold_allocator.free(physical_id)
