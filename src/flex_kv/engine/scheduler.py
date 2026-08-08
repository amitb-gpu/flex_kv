"""Continuous Batching Scheduler with Dynamic KV Tiering."""

from typing import List, Tuple, Dict, Optional
from collections import deque
from flex_kv.engine.sequence import Sequence, SequenceStatus
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool


class Scheduler:
    """Manages active sequence queues, VRAM page allocations, and tier transitions."""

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

    def add_sequence(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> Tuple[List[Sequence], bool]:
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

        for seq in self.running:
            if seq.total_tokens % seq.block_size == 1 and seq.total_tokens > 1:
                if self.hot_allocator.num_free_blocks > 0:
                    new_block = self.hot_allocator.allocate()
                    seq.add_block(new_block, tier="hot")
                else:
                    self._compress_oldest_hot_block(seq)
                    new_block = self.hot_allocator.allocate()
                    seq.add_block(new_block, tier="hot")

            self._apply_tiering_policy(seq)

        active_batch = []
        for seq in list(self.running):
            if seq.is_finished():
                self._free_sequence(seq)
                self.running.remove(seq)
            else:
                active_batch.append(seq)

        is_prefill = any(len(s.output_token_ids) == 0 for s in active_batch)
        return active_batch, is_prefill

    def _apply_tiering_policy(self, seq: Sequence) -> None:
        if self.cold_allocator is None:
            return

        hot_logical_indices = [
            idx for idx, tier in seq.block_tiers.items() if tier == "hot"
        ]

        while len(hot_logical_indices) > self.max_hot_blocks_per_seq:
            if self.cold_allocator.num_free_blocks == 0:
                break

            oldest_logical_idx = hot_logical_indices.pop(0)
            old_hot_physical_id = seq.logical_block_table[oldest_logical_idx]

            cold_physical_id = self.cold_allocator.allocate()
            self.kv_pool.quantize_hot_to_cold(
                hot_block_id=old_hot_physical_id, cold_block_id=cold_physical_id
            )

            seq.mark_block_cold(oldest_logical_idx, cold_physical_id)
            self.hot_allocator.free(old_hot_physical_id)

    def _compress_oldest_hot_block(self, seq: Sequence) -> None:
        if self.cold_allocator and self.cold_allocator.num_free_blocks > 0:
            for idx, tier in seq.block_tiers.items():
                if tier == "hot":
                    hot_id = seq.logical_block_table[idx]
                    cold_id = self.cold_allocator.allocate()
                    self.kv_pool.quantize_hot_to_cold(hot_id, cold_id)
                    seq.mark_block_cold(idx, cold_id)
                    self.hot_allocator.free(hot_id)
                    break

    def _free_sequence(self, seq: Sequence) -> None:
        for logical_idx, physical_id in enumerate(seq.logical_block_table):
            tier = seq.block_tiers[logical_idx]
            if tier == "hot":
                self.hot_allocator.free(physical_id)
            elif tier == "cold" and self.cold_allocator:
                self.cold_allocator.free(physical_id)
