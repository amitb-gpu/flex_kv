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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scheduler_predictive_allocation_speculative_decoding():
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
        max_hot_blocks_per_seq=4,
    )

    # 1. Create a sequence with 12 prompt tokens, block size is 16.
    # It fits within 1 block (12 <= 16).
    seq = Sequence(
        seq_id=1, prompt_token_ids=list(range(12)), max_tokens=20, block_size=16
    )
    scheduler.add_sequence(seq)

    # Prefill step: schedules sequence and allocates 1 block.
    # Since len(seq.output_token_ids) == 0, predictive allocation is NOT evaluated.
    active_batch, is_prefill = scheduler.schedule(tokens_to_generate=4)
    assert len(active_batch) == 1
    assert is_prefill is True
    assert len(seq.logical_block_table) == 1
    assert hot_allocator.num_allocated_blocks == 1

    # 2. Add an output token to simulate the start of decoding.
    seq.append_token(101)  # seq.total_tokens = 13.
    assert len(seq.output_token_ids) > 0

    # 3. If tokens_to_generate is 1 (standard decode), predicted_total_tokens = 13 + 1 = 14.
    # 14 <= 16, so no additional block should be allocated yet.
    active_batch, is_prefill = scheduler.schedule(tokens_to_generate=1)
    assert len(active_batch) == 1
    assert is_prefill is False
    assert len(seq.logical_block_table) == 1
    assert hot_allocator.num_allocated_blocks == 1

    # 4. If tokens_to_generate is 4 (speculative decode with draft length 4),
    # predicted_total_tokens = 13 + 4 = 17.
    # 17 > 16, which crosses the boundary of the first block.
    # Predictive allocation should allocate an additional block.
    active_batch, is_prefill = scheduler.schedule(tokens_to_generate=4)
    assert len(active_batch) == 1
    assert is_prefill is False
    assert len(seq.logical_block_table) == 2
    assert hot_allocator.num_allocated_blocks == 2

