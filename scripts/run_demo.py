"""End-to-End Demo Script for FlexKV Continuous Batching Engine."""

import torch
import time
from flex_kv.memory.block_allocator import BlockAllocator
from flex_kv.memory.kv_pool import KVPool
from flex_kv.engine.sequence import Sequence, SequenceStatus
from flex_kv.engine.scheduler import Scheduler
from flex_kv.kernels.paged_attention import paged_attention_decode


def run_flexkv_demo():
    print("=" * 80)
    print("⚡ FlexKV Engine: Continuous Batching & Dynamic Tiering Demo")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_heads = 8
    head_dim = 64
    block_size = 16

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
        max_hot_blocks_per_seq=2,
    )

    sequences = [
        Sequence(seq_id=0, prompt_token_ids=list(range(64)), max_tokens=32, block_size=block_size),
        Sequence(seq_id=1, prompt_token_ids=list(range(48)), max_tokens=32, block_size=block_size),
        Sequence(seq_id=2, prompt_token_ids=list(range(32)), max_tokens=32, block_size=block_size),
        Sequence(seq_id=3, prompt_token_ids=list(range(80)), max_tokens=32, block_size=block_size),
    ]

    for seq in sequences:
        scheduler.add_sequence(seq)

    step = 0
    print("\nStarting Continuous Generation Loop...\n")

    while True:
        active_batch, is_prefill = scheduler.schedule()
        if not active_batch:
            print("\nAll sequences completed successfully!")
            break

        step += 1
        batch_size = len(active_batch)

        max_blocks_in_batch = max(len(seq.logical_block_table) for seq in active_batch)
        block_tables = torch.zeros((batch_size, max_blocks_in_batch), dtype=torch.int32, device=device)
        seq_lens = torch.zeros((batch_size,), dtype=torch.int32, device=device)

        for idx, seq in enumerate(active_batch):
            seq_lens[idx] = seq.total_tokens
            for b_idx, phys_id in enumerate(seq.logical_block_table):
                block_tables[idx, b_idx] = phys_id

        query = torch.randn((batch_size, num_heads, head_dim), dtype=torch.bfloat16, device=device)
        _ = paged_attention_decode(
            query=query,
            k_cache=kv_pool.hot_k_cache,
            v_cache=kv_pool.hot_v_cache,
            block_tables=block_tables,
            seq_lens=seq_lens,
        )

        for seq in active_batch:
            seq.append_output_token(100 + step)

        if step % 5 == 0 or step == 1:
            hot_used = 32 - hot_allocator.num_free_blocks
            cold_used = 32 - cold_allocator.num_free_blocks
            print(
                f"Step {step:<2} | Active Seqs: {batch_size} | "
                f"BF16 Hot Blocks: {hot_used}/32 | FP8 Cold Blocks: {cold_used}/32"
            )

    print("=" * 80)


if __name__ == "__main__":
    run_flexkv_demo()
