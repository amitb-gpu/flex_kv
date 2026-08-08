"""Pre-allocated Dual-Tier GPU Memory Pool for KV Tensors."""

import torch
from typing import Tuple, Optional


class KVPool:
    """Manages GPU physical memory tensors across Hot (BF16/FP16) and Cold (FP8) tiers.

    Tensor shape layout per block:
      Key:   [num_blocks, num_kv_heads, block_size, head_dim]
      Value: [num_blocks, num_kv_heads, block_size, head_dim]
    """

    def __init__(
        self,
        num_hot_blocks: int,
        num_cold_blocks: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        hot_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ):
        self.num_hot_blocks = num_hot_blocks
        self.num_cold_blocks = num_cold_blocks
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.hot_dtype = hot_dtype
        self.device = torch.device(device)

        # 1. Hot Tier Allocation (BF16/FP16)
        self.hot_k_cache = torch.empty(
            (num_hot_blocks, num_kv_heads, block_size, head_dim),
            dtype=hot_dtype,
            device=self.device,
        )
        self.hot_v_cache = torch.empty(
            (num_hot_blocks, num_kv_heads, block_size, head_dim),
            dtype=hot_dtype,
            device=self.device,
        )

        # 2. Cold Tier Allocation (FP8 e4m3fn + FP32 block scale factor)
        self.cold_dtype = torch.float8_e4m3fn
        if num_cold_blocks > 0:
            self.cold_k_cache = torch.empty(
                (num_cold_blocks, num_kv_heads, block_size, head_dim),
                dtype=self.cold_dtype,
                device=self.device,
            )
            self.cold_v_cache = torch.empty(
                (num_cold_blocks, num_kv_heads, block_size, head_dim),
                dtype=self.cold_dtype,
                device=self.device,
            )
            # Per-block per-head quantization scales
            self.cold_k_scales = torch.empty(
                (num_cold_blocks, num_kv_heads, 1, 1),
                dtype=torch.float32,
                device=self.device,
            )
            self.cold_v_scales = torch.empty(
                (num_cold_blocks, num_kv_heads, 1, 1),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self.cold_k_cache = None
            self.cold_v_cache = None
            self.cold_k_scales = None
            self.cold_v_scales = None

    def write_hot_block(
        self,
        hot_block_id: int,
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor,
        slot_offset: int = 0,
    ) -> None:
        """Writes incoming Key/Value tensors into a hot physical block.

        Args:
            hot_block_id (int): Target physical block in hot pool.
            k_tensor (Tensor): [num_kv_heads, num_tokens, head_dim]
            v_tensor (Tensor): [num_kv_heads, num_tokens, head_dim]
            slot_offset (int): Starting token offset within the block.
        """
        num_tokens = k_tensor.shape[1]
        end_offset = slot_offset + num_tokens

        if end_offset > self.block_size:
            raise ValueError(f"Write exceeds block boundaries: {end_offset} > {self.block_size}")

        self.hot_k_cache[hot_block_id, :, slot_offset:end_offset, :] = k_tensor
        self.hot_v_cache[hot_block_id, :, slot_offset:end_offset, :] = v_tensor

    def quantize_hot_to_cold(
        self, hot_block_id: int, cold_block_id: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantizes a hot BF16 block into a cold FP8 block with scale factor calculation."""
        if self.cold_k_cache is None:
            raise RuntimeError("Cold pool is not allocated.")

        k_fp16 = self.hot_k_cache[hot_block_id]  # [num_kv_heads, block_size, head_dim]
        v_fp16 = self.hot_v_cache[hot_block_id]

        # Symmetric channel/block-wise max scale
        k_max = torch.amax(torch.abs(k_fp16), dim=(-2, -1), keepdim=True).clamp(min=1e-8)
        v_max = torch.amax(torch.abs(v_fp16), dim=(-2, -1), keepdim=True).clamp(min=1e-8)

        fp8_max = torch.finfo(self.cold_dtype).max
        k_scale = k_max / fp8_max
        v_scale = v_max / fp8_max

        # Quantize and store
        self.cold_k_cache[cold_block_id] = (k_fp16 / k_scale).to(self.cold_dtype)
        self.cold_v_cache[cold_block_id] = (v_fp16 / v_scale).to(self.cold_dtype)

        self.cold_k_scales[cold_block_id] = k_scale
        self.cold_v_scales[cold_block_id] = v_scale

        return k_scale, v_scale
