"""Automated Throughput and Memory Benchmark for FlexKV Engine."""

import torch
import time
import math
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool
from flex_kv.kernels.paged_attention import paged_attention_decode


def benchmark_naive_pytorch(
    batch_size: int, seq_len: int, num_heads: int, head_dim: int, num_iters: int = 50
) -> tuple[float, float]:
    """Baseline PyTorch standard unpaged attention iteration."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.cuda.reset_peak_memory_stats()

    # Pre-allocate contiguous unpaged KV cache
    q = torch.randn((batch_size, num_heads, head_dim), dtype=dtype, device=device)
    k = torch.randn((batch_size, num_heads, seq_len, head_dim), dtype=dtype, device=device)
    v = torch.randn((batch_size, num_heads, seq_len, head_dim), dtype=dtype, device=device)

    # Warmup
    for _ in range(10):
        scores = torch.matmul(q.unsqueeze(2), k.transpose(-1, -2)) / math.sqrt(head_dim)
        attn = torch.softmax(scores, dim=-1)
        _ = torch.matmul(attn, v).squeeze(2)
    torch.cuda.synchronize()

    # Benchmark loop
    start = time.perf_counter()
    for _ in range(num_iters):
        scores = torch.matmul(q.unsqueeze(2), k.transpose(-1, -2)) / math.sqrt(head_dim)
        attn = torch.softmax(scores, dim=-1)
        _ = torch.matmul(attn, v).squeeze(2)
    torch.cuda.synchronize()
    elapsed_ms = ((time.perf_counter() - start) / num_iters) * 1000.0

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return elapsed_ms, peak_vram_mb


def benchmark_flex_kv(
    batch_size: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    block_size: int = 16,
    enable_fp8_cold: bool = True,
    num_iters: int = 50,
) -> tuple[float, float]:
    """FlexKV PagedAttention (BF16 Hot + FP8 Cold)."""
    device = "cuda"
    dtype = torch.bfloat16
    torch.cuda.reset_peak_memory_stats()

    blocks_per_seq = (seq_len + block_size - 1) // block_size
    total_blocks = batch_size * blocks_per_seq

    hot_blocks = total_blocks if not enable_fp8_cold else max(1, total_blocks // 2)
    cold_blocks = 0 if not enable_fp8_cold else (total_blocks - hot_blocks)

    hot_allocator = BlockAllocator(num_blocks=total_blocks, block_size=block_size)
    cold_allocator = (
        BlockAllocator(num_blocks=total_blocks, block_size=block_size)
        if enable_fp8_cold
        else None
    )

    kv_pool = KVPool(
        num_hot_blocks=total_blocks,
        num_cold_blocks=total_blocks if enable_fp8_cold else 0,
        num_kv_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        device=device,
    )

    q = torch.randn((batch_size, num_heads, head_dim), dtype=dtype, device=device)
    block_tables = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(
        batch_size, blocks_per_seq
    )
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

    # Populate dummy physical blocks
    k_dummy = torch.randn((num_heads, block_size, head_dim), dtype=dtype, device=device)
    v_dummy = torch.randn((num_heads, block_size, head_dim), dtype=dtype, device=device)
    for b in range(total_blocks):
        kv_pool.write_hot_block(b, k_dummy, v_dummy)
        if enable_fp8_cold and b % 2 == 1:
            kv_pool.quantize_hot_to_cold(b, b)

    # Warmup
    for _ in range(10):
        _ = paged_attention_decode(
            q, kv_pool.hot_k_cache, kv_pool.hot_v_cache, block_tables, seq_lens
        )
    torch.cuda.synchronize()

    # Benchmark loop
    start = time.perf_counter()
    for _ in range(num_iters):
        _ = paged_attention_decode(
            q, kv_pool.hot_k_cache, kv_pool.hot_v_cache, block_tables, seq_lens
        )
    torch.cuda.synchronize()
    elapsed_ms = ((time.perf_counter() - start) / num_iters) * 1000.0

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return elapsed_ms, peak_vram_mb


def run_benchmark_suite():
    print("=" * 80)
    print("⚡ FlexKV Engine Performance Benchmark Suite")
    print("Hardware: NVIDIA GeForce RTX 5090")
    print("=" * 80)

    num_heads = 16
    head_dim = 128
    batch_size = 16
    context_lengths = [1024, 4096, 8192]

    header = f"{'Context':<10} | {'Mode':<22} | {'Latency (ms)':<14} | {'Tokens/sec':<12} | {'Peak VRAM (MB)':<14}"
    print(header)
    print("-" * len(header))

    for seq_len in context_lengths:
        # 1. PyTorch Naive Baseline
        t_naive, vram_naive = benchmark_naive_pytorch(batch_size, seq_len, num_heads, head_dim)
        tok_naive = (batch_size / (t_naive / 1000.0))
        print(f"{seq_len:<10} | {'Naive PyTorch Unpaged':<22} | {t_naive:<14.2f} | {tok_naive:<12.1f} | {vram_naive:<14.1f}")

        # 2. Standard Paged (BF16 Hot Only)
        t_paged, vram_paged = benchmark_flex_kv(batch_size, seq_len, num_heads, head_dim, enable_fp8_cold=False)
        tok_paged = (batch_size / (t_paged / 1000.0))
        print(f"{seq_len:<10} | {'Paged (BF16 Only)':<22} | {t_paged:<14.2f} | {tok_paged:<12.1f} | {vram_paged:<14.1f}")

        # 3. FlexKV (Hybrid BF16 + FP8 Cold Tier)
        t_flex, vram_flex = benchmark_flex_kv(batch_size, seq_len, num_heads, head_dim, enable_fp8_cold=True)
        tok_flex = (batch_size / (t_flex / 1000.0))
        print(f"{seq_len:<10} | {'FlexKV (BF16 + FP8)':<22} | {t_flex:<14.2f} | {tok_flex:<12.1f} | {vram_flex:<14.1f}")
        print("-" * len(header))


if __name__ == "__main__":
    run_benchmark_suite()
