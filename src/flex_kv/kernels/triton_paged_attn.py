"""Fused Triton Kernel for Paged Attention Decoding with FP8 Support."""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention_decode_kernel(
    Q,  # [num_seqs, num_heads, head_dim]
    K_cache,  # [num_blocks, num_kv_heads, block_size, head_dim]
    V_cache,  # [num_blocks, num_kv_heads, block_size, head_dim]
    K_scales,  # [num_blocks, num_kv_heads, 1, 1]
    V_scales,  # [num_blocks, num_kv_heads, 1, 1]
    Block_Tables,  # [num_seqs, max_blocks_per_seq]
    Seq_Lens,  # [num_seqs]
    Out,  # [num_seqs, num_heads, head_dim]
    sm_scale: tl.constexpr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_btb,
    stride_bts,
    stride_ot,
    stride_oh,
    stride_od,
    IS_FP8: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    kv_head_idx = head_idx

    cur_seq_len = tl.load(Seq_Lens + seq_idx)
    num_blocks = tl.cdiv(cur_seq_len, BLOCK_SIZE)

    # Load Query vector
    q_offs = tl.arange(0, HEAD_DIM)
    q_ptr = Q + seq_idx * stride_qt + head_idx * stride_qh + q_offs * stride_qd
    q = tl.load(q_ptr)

    # Online Softmax accumulators
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    # Loop over physical KV blocks
    for block_idx in range(num_blocks):
        physical_block_id = tl.load(
            Block_Tables + seq_idx * stride_btb + block_idx * stride_bts
        )

        start_token_idx = block_idx * BLOCK_SIZE
        tokens_in_block = min(BLOCK_SIZE, cur_seq_len - start_token_idx)
        token_mask = tl.arange(0, BLOCK_SIZE) < tokens_in_block

        k_offs_s = tl.arange(0, BLOCK_SIZE)[:, None]
        k_offs_d = tl.arange(0, HEAD_DIM)[None, :]

        k_ptr = (
            K_cache
            + physical_block_id * stride_kb
            + kv_head_idx * stride_kh
            + k_offs_s * stride_ks
            + k_offs_d * stride_kd
        )
        k = tl.load(k_ptr, mask=token_mask[:, None], other=0.0)

        if IS_FP8:
            k_scale_ptr = K_scales + physical_block_id * stride_kb
            k_scale = tl.load(k_scale_ptr)
            k = k.to(tl.float32) * k_scale
        else:
            k = k.to(tl.float32)

        q_f32 = q.to(tl.float32)
        scores = tl.sum(k * q_f32[None, :], axis=1) * sm_scale
        scores = tl.where(token_mask, scores, -float("inf"))

        m_b = tl.max(scores, axis=0)
        m_new = max(m_i, m_b)

        alpha = tl.exp(m_i - m_new)
        p_b = tl.exp(scores - m_new)
        p_b = tl.where(token_mask, p_b, 0.0)

        l_i = l_i * alpha + tl.sum(p_b, axis=0)
        m_i = m_new

        v_ptr = (
            V_cache
            + physical_block_id * stride_vb
            + kv_head_idx * stride_vh
            + k_offs_s * stride_vs
            + k_offs_d * stride_vd
        )
        v = tl.load(v_ptr, mask=token_mask[:, None], other=0.0)

        if IS_FP8:
            v_scale_ptr = V_scales + physical_block_id * stride_vb
            v_scale = tl.load(v_scale_ptr)
            v = v.to(tl.float32) * v_scale
        else:
            v = v.to(tl.float32)

        acc = acc * alpha + tl.sum(p_b[:, None] * v, axis=0)

    out_f32 = acc / l_i
    out_ptr = Out + seq_idx * stride_ot + head_idx * stride_oh + q_offs * stride_od
    tl.store(out_ptr, out_f32.to(Out.dtype.element_ty))
