"""Tests for Triton PagedAttention kernel numerical correctness."""

import pytest
import torch
import math
from flex_kv.kernels.paged_attention import paged_attention_decode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_attention_vs_torch():
    torch.manual_seed(42)
    num_seqs = 2
    num_heads = 4
    head_dim = 64
    block_size = 16
    seq_len = 32

    q = torch.randn((num_seqs, num_heads, head_dim), dtype=torch.float16, device="cuda")
    k_cache = torch.randn((4, num_heads, block_size, head_dim), dtype=torch.float16, device="cuda")
    v_cache = torch.randn((4, num_heads, block_size, head_dim), dtype=torch.float16, device="cuda")

    block_tables = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([seq_len, seq_len], dtype=torch.int32, device="cuda")

    triton_out = paged_attention_decode(q, k_cache, v_cache, block_tables, seq_lens)

    k_seq0 = torch.cat([k_cache[0], k_cache[1]], dim=1)
    v_seq0 = torch.cat([v_cache[0], v_cache[1]], dim=1)

    scores = torch.matmul(q[0].unsqueeze(1), k_seq0.transpose(-1, -2)) / math.sqrt(head_dim)
    attn_weights = torch.softmax(scores, dim=-1)
    ref_out0 = torch.matmul(attn_weights, v_seq0).squeeze(1)

    assert torch.allclose(triton_out[0], ref_out0, atol=1e-2, rtol=1e-2)
