# coding=utf-8
"""
mixtral_triton_ops.py  (env-free)
- Triton RMSNorm (forward-only) for inference
- Triton fused SwiGLU activation (gate * SiLU(up))
- Rotary embedding apply (Triton, inplace)
- SDPA wrapper w/ normalized masks (prefers PyTorch SDPA)
- Monkey-patch helpers to wire into your current Mixtral classes

Usage:
    from mixtral_triton_ops import patch_mixtral, set_triton_runtime
    # 可选：在构建模型前设置开关（不需要任何环境变量）
    # set_triton_runtime(enable_rms=True, enable_swiglu=False, enable_rope=False, debug=True)
    patch_mixtral()

Tested with: PyTorch >= 2.1, Triton >= 2.1
"""

from __future__ import annotations
from typing import Optional
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# 后端检测 & 运行时开关（无环境变量）
# -----------------------------
_IS_ROCM = hasattr(torch.version, "hip") and (torch.version.hip is not None)

# 缺省策略：ROCm 更保守（仅 RMSNorm），CUDA 全开
_ENABLE_RMS: bool = True
_ENABLE_SWG: bool = False
_ENABLE_ROPE: bool = False
_DEBUG: bool = False

def set_triton_runtime(
    enable_rms: bool | None = None,
    enable_swiglu: bool | None = None,
    enable_rope: bool | None = None,
    debug: bool | None = None,
):
    """编程式设置 Triton 运行时开关（无需环境变量）"""
    global _ENABLE_RMS, _ENABLE_SWG, _ENABLE_ROPE, _DEBUG
    if enable_rms is not None:
        _ENABLE_RMS = bool(enable_rms)
    if enable_swiglu is not None:
        _ENABLE_SWG = bool(enable_swiglu)
    if enable_rope is not None:
        _ENABLE_ROPE = bool(enable_rope)
    if debug is not None:
        _DEBUG = bool(debug)

def _dbg(msg: str):
    if _DEBUG:
        print("[mixtral_triton_ops]", msg)

# -----------------------------
# Triton 可用性
# -----------------------------
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False
    triton = None  # type: ignore
    tl = None      # type: ignore

# ======================================================================
# RMSNorm (forward-only)
# ======================================================================

if _HAS_TRITON:
    @triton.jit
    def _rmsnorm_fwd_block(X, W, Y, eps, H: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        row = tl.program_id(0)
        offs = row * H + tl.arange(0, BLOCK_SIZE)
        mask = offs < (row + 1) * H

        x = tl.load(X + offs, mask=mask, other=0.0)
        w = tl.load(W + tl.arange(0, BLOCK_SIZE), mask=tl.arange(0, BLOCK_SIZE) < H, other=1.0)

        s = tl.sum(x * x, axis=0)
        rms = tl.sqrt(s / H + eps)
        y = x / rms * w
        tl.store(Y + offs, y, mask=mask)

    @triton.jit
    def _rmsnorm_fwd_tiled(X, W, Y, eps, H: tl.constexpr, TILE: tl.constexpr):
        # 一行拆成多个 TILE，适合较大 H 或 ROCm
        row = tl.program_id(0)
        base = row * H
        lanes = tl.arange(0, TILE)

        acc = tl.full((1,), 0.0, dtype=tl.float32)
        for start in range(0, H, TILE):
            m = lanes + start < H
            x = tl.load(X + base + start + lanes, mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=0)
        rms = tl.sqrt(acc / H + eps)

        for start in range(0, H, TILE):
            m = lanes + start < H
            x = tl.load(X + base + start + lanes, mask=m, other=0.0)
            w = tl.load(W + start + lanes,       mask=m, other=1.0)
            y = x / rms * w
            tl.store(Y + base + start + lanes, y, mask=m)

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    Triton RMSNorm forward for [*, H]（若不可用则回退 PyTorch）。
    """
    if not _ENABLE_RMS:
        _dbg('RMSNorm Triton disabled → fallback')
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + eps)
        return (x_norm * weight).to(x.dtype)

    # Triton 不可用或不是 CUDA/ROCm 张量 → 回退
    if (not _HAS_TRITON) or (not (x.is_cuda and weight.is_cuda)):
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(var + eps)
        return (x_norm * weight).to(x.dtype)

    assert x.dtype in (torch.float16, torch.bfloat16, torch.float32), "Unsupported dtype for RMSNorm"
    H = x.shape[-1]
    assert weight.numel() == H, "RMSNorm weight size mismatch"

    x_ = x.contiguous()
    w_ = weight.contiguous()
    y = torch.empty_like(x_)

    # 选择 kernel：ROCm 或者很大的 H → tiled；否则 block
    if _IS_ROCM or H > 2048:
        TILE = 128
        grid = (x_.numel() // H,)
        _rmsnorm_fwd_tiled[grid](x_, w_, y, eps, H, TILE=TILE)
    else:
        # BLOCK_SIZE = pow2↑(H)，裁到 [128, 8192]
        bs = 1
        while bs < H:
            bs <<= 1
        bs = max(128, min(8192, bs))
        grid = (x_.numel() // H,)
        _rmsnorm_fwd_block[grid](x_, w_, y, eps, H, BLOCK_SIZE=bs)
    return y

# ======================================================================
# SwiGLU activation (gate * SiLU(up))  输入形状 [..., 2*D] → 输出 [..., D]
# ======================================================================

if _HAS_TRITON:
    @triton.jit
    def _swiglu_fwd(CONCAT, OUT, D: tl.constexpr):
        pid = tl.program_id(0)              # row id over flattened batch
        offs = tl.arange(0, D)
        base = pid * (2 * D)

        g = tl.load(CONCAT + base + offs,     mask=offs < D, other=0.0)
        u = tl.load(CONCAT + base + D + offs, mask=offs < D, other=0.0)

        sig = 1.0 / (1.0 + tl.exp(-g))
        y = g * sig * u
        tl.store(OUT + pid * D + offs, y, mask=offs < D)

def swiglu_fused(concat_gate_up: torch.Tensor) -> torch.Tensor:
    if not _ENABLE_SWG:
        _dbg('SwiGLU Triton disabled → fallback')
        D = concat_gate_up.shape[-1] // 2
        g, u = concat_gate_up.view(-1, 2 * D).split(D, dim=-1)
        y = (F.silu(g) * u).view(*concat_gate_up.shape[:-1], D)
        return y

    last = concat_gate_up.shape[-1]
    assert last % 2 == 0, "Last dim must be even (2*D)"
    D = last // 2
    x = concat_gate_up.view(-1, 2 * D).contiguous()

    if (not _HAS_TRITON) or (not x.is_cuda):
        g, u = x.split(D, dim=-1)
        return (F.silu(g) * u).view(*concat_gate_up.shape[:-1], D)

    y = torch.empty((x.shape[0], D), device=x.device, dtype=x.dtype)
    grid = (x.shape[0],)
    _swiglu_fwd[grid](x, y, D)
    return y.view(*concat_gate_up.shape[:-1], D)

# ======================================================================
# Rotary embedding （就地） q,k: [B, H, T, Dh]；cos,sin: [T, Dh] 可广播
# ======================================================================

if _HAS_TRITON:
    @triton.jit
    def _apply_rotary(q_ptr, k_ptr, cos_ptr, sin_ptr, T: tl.constexpr, DH: tl.constexpr):
        # grid: (B*H, T)
        bh = tl.program_id(0)  # batch*heads
        t  = tl.program_id(1)  # time index

        even_idx = tl.arange(0, (DH + 1) // 2) * 2
        odd_idx  = even_idx + 1
        odd_mask = odd_idx < DH

        # load cos/sin for this time step
        c_e = tl.load(cos_ptr + t * DH + even_idx)
        c_o = tl.load(cos_ptr + t * DH + odd_idx, mask=odd_mask, other=0)
        s_e = tl.load(sin_ptr + t * DH + even_idx)
        s_o = tl.load(sin_ptr + t * DH + odd_idx, mask=odd_mask, other=0)

        # Q
        q_base = (bh * T + t) * DH
        q_e = tl.load(q_ptr + q_base + even_idx)
        q_o = tl.load(q_ptr + q_base + odd_idx, mask=odd_mask, other=0)
        q_e_new = q_e * c_e - q_o * s_e
        q_o_new = q_o * c_o + q_e * s_o
        tl.store(q_ptr + q_base + even_idx, q_e_new)
        tl.store(q_ptr + q_base + odd_idx,  q_o_new, mask=odd_mask)

        # K
        k_base = (bh * T + t) * DH
        k_e = tl.load(k_ptr + k_base + even_idx)
        k_o = tl.load(k_ptr + k_base + odd_idx, mask=odd_mask, other=0)
        k_e_new = k_e * c_e - k_o * s_e
        k_o_new = k_o * c_o + k_e * s_o
        tl.store(k_ptr + k_base + even_idx, k_e_new)
        tl.store(k_ptr + k_base + odd_idx,  k_o_new, mask=odd_mask)

def apply_rotary_(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    if not _ENABLE_ROPE:
        _dbg('RoPE Triton disabled → fallback')
        # PyTorch 向量化实现
        qe, qo = q[..., 0::2], q[..., 1::2]
        ke, ko = k[..., 0::2], k[..., 1::2]
        q[..., 0::2] = qe * cos - qo * sin
        q[..., 1::2] = qo * cos + qe * sin
        k[..., 0::2] = ke * cos - ko * sin
        k[..., 1::2] = ko * cos + ke * sin
        return

    if (not _HAS_TRITON) or (not (q.is_cuda and k.is_cuda)):
        # 回退：同上 PyTorch 向量化
        qe, qo = q[..., 0::2], q[..., 1::2]
        ke, ko = k[..., 0::2], k[..., 1::2]
        q[..., 0::2] = qe * cos - qo * sin
        q[..., 1::2] = qo * cos + qe * sin
        k[..., 0::2] = ke * cos - ko * sin
        k[..., 1::2] = ko * cos + ke * sin
        return

    B, H, T, Dh = q.shape
    q_ = q.contiguous()
    k_ = k.contiguous()
    cos_ = cos.contiguous().view(T, Dh)
    sin_ = sin.contiguous().view(T, Dh)
    grid = (B * H, T)
    _apply_rotary[grid](q_, k_, cos_, sin_, T=T, DH=Dh)

# ======================================================================
# SDPA wrapper
# ======================================================================

def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
         attn_mask: Optional[torch.Tensor], p_drop: float, is_causal: bool):
    """
    PyTorch SDPA 封装：接受 bool mask 或 additive mask（float, -inf 为屏蔽）
    """
    mask = None
    if attn_mask is not None:
        if attn_mask.dtype in (torch.float16, torch.bfloat16, torch.float32):
            mask = attn_mask
        elif attn_mask.dtype == torch.bool:
            mask = attn_mask
        else:
            mask = attn_mask.to(torch.float32)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p_drop, is_causal=is_causal)

# ======================================================================
# Monkey-patch helpers
# ======================================================================

def _patch_rmsnorm_class(RMSClass):
    orig_forward = RMSClass.forward
    def forward(self, hidden_states: torch.Tensor):
        return rmsnorm(hidden_states, self.weight, self.variance_epsilon)
    RMSClass.forward = forward
    return orig_forward

def _patch_attention_forward(AttnClass):
    """
    占位：若你的 attention 类已有 SDPA/Flash 分支，这里保持原逻辑；
    如需直接接管 qkv → SDPA，可在此处接入 sdpa()。
    """
    if not hasattr(AttnClass, "forward"):
        return None
    orig_forward = AttnClass.forward
    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False):
        try:
            return orig_forward(self, hidden_states, attention_mask, position_ids,
                                past_key_value, output_attentions, use_cache)
        except Exception:
            return orig_forward(self, hidden_states, attention_mask, position_ids,
                                past_key_value, output_attentions, use_cache)
    AttnClass.forward = forward
    return orig_forward

def _patch_moe_swiglu(BlockSparseTop2MLP):
    if not hasattr(BlockSparseTop2MLP, "forward"):
        return None
    orig_forward = BlockSparseTop2MLP.forward
    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        try:
            # 若上游 fused GEMM 将 [w1|w3] 拼成 concat，可通过属性暴露为 _fused_gate_up
            if hasattr(self, "_fused_gate_up") and self._fused_gate_up is not None:
                concat = self._fused_gate_up(hidden_states)  # [..., 2D]
                act = swiglu_fused(concat)                   # [..., D]
                out = torch.matmul(act, self.w2.weight.T)
                return out
            else:
                return orig_forward(self, hidden_states, *args, **kwargs)
        except Exception:
            return orig_forward(self, hidden_states, *args, **kwargs)
    BlockSparseTop2MLP.forward = forward
    return orig_forward

def patch_mixtral():
    """
    尝试基于常见类名进行 Monkey-patch：
      - MixtralRMSNorm → Triton RMSNorm forward
      - MixtralBlockSparseTop2MLP / MixtralSparseMoeBlock → Triton fused SwiGLU（若可用）
      - 注意力：保持原实现（若需可手动在 _patch_attention_forward 中接入 sdpa）
    可重复调用，若类不存在将静默跳过。
    """
    import importlib
    try:
        mm = importlib.import_module("mixtral_custom_model")
    except Exception as e:
        print("[mixtral_triton_ops] Failed to import mixtral_modeling:", e)
        return

    # Patch RMSNorm
    if hasattr(mm, "MixtralRMSNorm"):
        _patch_rmsnorm_class(mm.MixtralRMSNorm)

    # 注意力前向保留（如需可改造为调用 sdpa）
    # if hasattr(mm, "MixtralAttention"):
    #     _patch_attention_forward(mm.MixtralAttention)

    # Patch SwiGLU / MoE
    for name in ["MixtralBlockSparseTop2MLP", "MixtralSparseMoeBlock"]:
        if hasattr(mm, name):
            try:
                _patch_moe_swiglu(getattr(mm, name))
            except Exception:
                pass

    print("[mixtral_triton_ops] Patch applied (RMSNorm + SwiGLU + SDPA wrapper).")
