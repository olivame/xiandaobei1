
# kv_int8_cache.py
# MIT License
# ROCm/Triton friendly INT8 KV cache with per-(head, block) scales.

from __future__ import annotations
import torch
from torch import Tensor

class QuantizedKVCacheInt8:
    """
    INT8 KV cache for decode-time attention.

    Layout (batched):
      Kq, Vq: [L, B, H_kv, S, D] int8
      SK, SV: [L, B, H_kv, S, D//BLK] fp16/bf16 (scale per BLK along D)

    Notes:
    - Assumes you apply RoPE to K/V BEFORE writing into the cache.
    - Supports GQA (H_q can be a multiple of H_kv).
    - Works on CUDA/ROCm: PyTorch uses "cuda" device type on ROCm builds.
    """
    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        blk: int = 64,
        device: torch.device | str = "cuda",
        scale_dtype: torch.dtype = torch.float16,
        use_ema: bool = True,
        ema_alpha: float = 0.9,
    ):
        assert head_dim % blk == 0, "head_dim must be divisible by blk"
        self.L = n_layers
        self.B = batch_size
        self.H = n_kv_heads
        self.S = max_seq_len
        self.D = head_dim
        self.BLK = blk
        self.device = torch.device(device)
        self.scale_dtype = scale_dtype
        self.use_ema = use_ema
        self.ema_alpha = float(ema_alpha)

        # INT8 tensor storage: [L, B, H, S, D]
        self.Kq = torch.empty((self.L, self.B, self.H, self.S, self.D), dtype=torch.int8, device=self.device)
        self.Vq = torch.empty_like(self.Kq)

        # Per-block scales: [L, B, H, S, D//BLK]
        nb = self.D // self.BLK
        self.SK = torch.empty((self.L, self.B, self.H, self.S, nb), dtype=self.scale_dtype, device=self.device)
        self.SV = torch.empty_like(self.SK)

        # Optional EMA buffers: [L, B, H, nb]
        self._emaK = torch.zeros((self.L, self.B, self.H, nb), dtype=torch.float32, device=self.device)
        self._emaV = torch.zeros((self.L, self.B, self.H, nb), dtype=torch.float32, device=self.device)
        self._ema_init = torch.zeros((self.L, self.B, self.H, nb), dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def _quantize_per_block_int8(
        self,
        x_f: Tensor,                      # [H, D]
        ema_slot: Tensor | None,          # [H, D//BLK]
        ema_init_slot: Tensor | None,     # [H, D//BLK] (bool)
    ) -> tuple[Tensor, Tensor]:
        H, D = x_f.shape
        assert D == self.D and H == self.H
        blk = self.BLK

        # view as [H, D//blk, blk]
        xu = x_f.view(H, D).unfold(-1, blk, blk)  # [H, nb, blk]
        amax = xu.abs().amax(dim=-1).clamp_min(1e-8)  # [H, nb]

        if ema_slot is not None and ema_init_slot is not None:
            # init where needed
            mask_new = ~ema_init_slot
            if mask_new.any():
                ema_slot[mask_new] = amax[mask_new]
                ema_init_slot[mask_new] = True
            # EMA update
            ema_slot.mul_(self.ema_alpha).add_(amax, alpha=(1.0 - self.ema_alpha))
            amax = ema_slot

        scale = (amax / 127.0).to(self.scale_dtype)  # [H, nb]
        # quantize
        xq = torch.round(xu / scale.unsqueeze(-1))
        xq = xq.clamp_(-127, 127).to(torch.int8).contiguous().view(H, D)  # [H, D]
        return xq, scale

    @torch.no_grad()
    def write_token(
        self,
        layer_id: int,
        batch_id: int,
        pos: int,
        K_f: Tensor,
        V_f: Tensor,
    ) -> None:
        """
        Quantize and write one token of K/V into the cache.
        Inputs K_f, V_f can be:
          - [H, D]
          - [1, H, 1, D]
          - [H, 1, D]
        They must have already had RoPE applied.
        """
        # normalize shapes to [H, D]
        if K_f.dim() == 4:  # [B=1, H, T=1, D]
            K_f = K_f[0, :, 0, :].contiguous()
            V_f = V_f[0, :, 0, :].contiguous()
        elif K_f.dim() == 3:  # [H, T=1, D]
            K_f = K_f[:, 0, :].contiguous()
            V_f = V_f[:, 0, :].contiguous()
        elif K_f.dim() == 2:
            pass
        else:
            raise ValueError(f"Unexpected K/V shape: {K_f.shape}")

        assert K_f.shape == (self.H, self.D), "K shape mismatch"
        assert V_f.shape == (self.H, self.D), "V shape mismatch"
        assert 0 <= layer_id < self.L
        assert 0 <= batch_id < self.B
        assert 0 <= pos < self.S

        # choose EMA slots
        emaK = self._emaK[layer_id, batch_id] if self.use_ema else None
        emaV = self._emaV[layer_id, batch_id] if self.use_ema else None
        emaInit = self._ema_init[layer_id, batch_id] if self.use_ema else None

        Kq, sK = self._quantize_per_block_int8(K_f, emaK, emaInit)
        Vq, sV = self._quantize_per_block_int8(V_f, emaV, emaInit)

        self.Kq[layer_id, batch_id, :, pos, :] = Kq
        self.Vq[layer_id, batch_id, :, pos, :] = Vq
        self.SK[layer_id, batch_id, :, pos, :] = sK
        self.SV[layer_id, batch_id, :, pos, :] = sV


@torch.no_grad()
def quantize_write_kv_int8(
    cache: QuantizedKVCacheInt8,
    layer_id: int,
    batch_id: int,
    pos: int,
    K_f: Tensor,
    V_f: Tensor,
) -> None:
    cache.write_token(layer_id, batch_id, pos, K_f, V_f)
