"""Tests for Sequence management and Scheduler dynamic tiering."""

import pytest
import torch
from flex_kv.engine.sequence import Sequence, SequenceStatus
from flex_kv.engine.scheduler import Scheduler
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scheduler_lifecycle_and_tiering():
    hot_allocator = BlockAllocator(num_blocks=8, block_size=16)
    cold_allocator = BlockAllocator(num_blocks=8, block_size=16)

    pool = KVPool(
        num_hot_blocks=8,
        num_cold_blocks=8,
        num_kv_heads=2,
        head_dim=32,
        block_size=16,
        device="cuda",
    )

    scheduler = Scheduler(
        hot_allocator=hot_allocator,
        cold_allocator=cold_allocator,
        kv_pool=pool,
        max_hot_blocks_per_seq=2,
    )

    seq = Sequence(
        seq_id=0, prompt_token_ids=list(range(80)), max_tokens=10, block_size=16
    )
    scheduler.add_sequence(seq)

    active_batch, _ = scheduler.schedule()
    assert len(active_batch) == 1
    assert seq.status == SequenceStatus.RUNNING

    hot_count = sum(1 for t in seq.block_tiers.values() if t == "hot")
    cold_count = sum(1 for t in seq.block_tiers.values() if t == "cold")

    assert hot_count == 2
    assert cold_count == 3
    assert hot_allocator.num_allocated_blocks == 2
    assert cold_allocator.num_allocated_blocks == 3
