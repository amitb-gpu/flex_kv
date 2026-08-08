"""Python API and Kernel Launcher for PagedAttention."""

import torch
import math
from flex_kv.kernels.triton_paged_attn import _paged_attention_decode_kernel


def paged_attention_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scales: torch.Tensor = None,
    v_scales: torch.Tensor = None,
    sm_scale: float = None,
) -> torch.Tensor:
    num_seqs, num_heads, head_dim = query.shape
    block_size = k_cache.shape[2]

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    output = torch.empty_like(query)
    is_fp8 = k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)

    grid = (num_seqs, num_heads)

    _paged_attention_decode_kernel[grid](
        query,
        k_cache,
        v_cache,
        k_scales if is_fp8 else query,
        v_scales if is_fp8 else query,
        block_tables,
        seq_lens,
        output,
        sm_scale,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_tables.stride(0),
        block_tables.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        IS_FP8=is_fp8,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
    )

    return output
