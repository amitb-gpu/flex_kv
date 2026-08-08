"""Unit tests for BlockAllocator and KVPool."""

import pytest
import torch
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool


def test_block_allocator_basic():
    allocator = BlockAllocator(num_blocks=4, block_size=16)
    assert allocator.num_free_blocks == 4

    b0 = allocator.allocate()
    b1 = allocator.allocate()
    assert allocator.num_free_blocks == 2
    assert allocator.get_ref_count(b0) == 1

    # Prefix caching reference increment
    allocator.ref_block(b0)
    assert allocator.get_ref_count(b0) == 2

    # First free decrements ref count, does not return to pool
    freed = allocator.free(b0)
    assert not freed
    assert allocator.num_free_blocks == 2

    # Second free returns to pool
    freed = allocator.free(b0)
    assert freed
    assert allocator.num_free_blocks == 3


def test_kv_pool_quantization():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for FP8 tensor tests")

    pool = KVPool(
        num_hot_blocks=2,
        num_cold_blocks=2,
        num_kv_heads=4,
        head_dim=64,
        block_size=16,
        device="cuda",
    )

    # Generate dummy hot tensors
    k_in = torch.randn((4, 16, 64), dtype=torch.bfloat16, device="cuda")
    v_in = torch.randn((4, 16, 64), dtype=torch.bfloat16, device="cuda")

    pool.write_hot_block(hot_block_id=0, k_tensor=k_in, v_tensor=v_in)
    pool.quantize_hot_to_cold(hot_block_id=0, cold_block_id=0)

    assert pool.cold_k_cache[0].dtype == torch.float8_e4m3fn
    assert pool.cold_k_scales[0].shape == (4, 1, 1)
