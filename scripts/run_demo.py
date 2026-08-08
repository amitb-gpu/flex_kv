"""End-to-End Execution Demo for FlexKV Engine."""

import torch
import time
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool
from flex_kv.engine.sequence import Sequence, SequenceStatus
from flex_kv.engine.scheduler import Scheduler
from flex_kv.kernels.paged_attention import paged_attention_decode


def run_flexkv_demo():
    print("=" * 60)
    print("🚀 Initializing FlexKV Engine on NVIDIA GeForce RTX 5090")
    print("=" * 60)

    # System parameters
    num_seqs = 4
    num_heads = 16
    head_dim = 128
    block_size = 16
    device = "cuda"

    # Allocators: 32 Hot Blocks (BF16), 32 Cold Blocks (FP8)
    hot_allocator = BlockAllocator(num_blocks=32, block_size=block_size)
    cold_allocator = BlockAllocator(num_blocks=32, block_size=block_size)

    kv_pool = KVPool(
        num_hot_blocks=32,
        num_cold_blocks=32,
        num_kv_heads=num_heads,
        head_dim=head_dim,
        block_size=block_size,
        device=device,
    )

    scheduler = Scheduler(
        hot_allocator=hot_allocator,
        cold_allocator=cold_allocator,
        kv_pool=kv_pool,
        max_hot_blocks_per_seq=2,  # Keep newest 2 blocks in BF16, quantize older to FP8
    )

    # 1. Create incoming sequences with varying prompt lengths
    prompts = [
        list(range(64)),   # 4 blocks
        list(range(128)),  # 8 blocks
        list(range(96)),   # 6 blocks
        list(range(48)),   # 3 blocks
    ]

    for i, p in enumerate(prompts):
        seq = Sequence(seq_id=i, prompt_token_ids=p, max_tokens=20, block_size=block_size)
        scheduler.add_sequence(seq)

    print(f"Queued {len(prompts)} sequences into scheduler queue.\n")

    # 2. Continuous Decoding Loop
    step = 0
    start_time = time.perf_counter()

    while scheduler.running or scheduler.waiting:
        step += 1
        active_batch, is_prefill = scheduler.schedule()

        if not active_batch:
            break

        # Simulate generating a dummy Query vector for each active sequence
        batch_size = len(active_batch)
        query = torch.randn((batch_size, num_heads, head_dim), dtype=torch.float16, device=device)

        # Build execution page tables and sequence length tensors for Triton kernel
        max_blocks_in_batch = max(s.num_blocks for s in active_batch)
        block_tables = torch.zeros((batch_size, max_blocks_in_batch), dtype=torch.int32, device=device)
        seq_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)

        for idx, seq in enumerate(active_batch):
            seq_lens[idx] = seq.total_tokens
            for b_idx, phys_id in enumerate(seq.logical_block_table):
                block_tables[idx, b_idx] = phys_id

        # Execute Triton PagedAttention kernel pass (hybrid Hot BF16 + Cold FP8)
        _ = paged_attention_decode(
            query=query,
            k_cache=kv_pool.hot_k_cache,
            v_cache=kv_pool.hot_v_cache,
            block_tables=block_tables,
            seq_lens=seq_lens,
        )

        # Append dummy output tokens to advance generation
        for seq in active_batch:
            seq.append_token(token_id=100)

        # Telemetry logging every 5 steps
        if step % 5 == 0 or step == 1:
            hot_allocated = hot_allocator.num_allocated_blocks
            cold_allocated = cold_allocator.num_allocated_blocks
            print(
                f"Step {step:02d} | Active Seqs: {batch_size} | "
                f"BF16 Hot Blocks: {hot_allocated}/32 | FP8 Cold Blocks: {cold_allocated}/32"
            )

    elapsed = (time.perf_counter() - start_time) * 1000
    print("-" * 60)
    print(f"✅ Finished execution in {elapsed:.2f} ms across {step} decode iterations.")
    print("=" * 60)


if __name__ == "__main__":
    run_flexkv_demo()
