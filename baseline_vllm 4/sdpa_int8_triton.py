
# sdpa_int8_triton_batched.py
# MIT License
# Batched Triton SDPA with in-tile INT8 dequantization for ROCm/CUDA.
# Author: ChatGPT (GPT-5 Thinking)

from __future__ import annotations
import torch
import triton
import triton.language as tl
from torch import Tensor

@triton.jit
def qk_int8_matvec_kernel_batched(
    Q_ptr,          # fp16/bf16 [B*Hq, D]
    K_ptr,          # int8      [B*Hkv, S, D]
    SK_ptr,         # fp16/bf16 [B*Hkv, S, D//BLK]
    Out_ptr,        # fp32      [B*Hq, S]
    BHQ: tl.constexpr,
    BHK: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    GROUP: tl.constexpr,        # Hq = Hkv * GROUP
    BLOCK_N: tl.constexpr,      # tile along S
    CHUNK: tl.constexpr,        # stripe along D
):
    pid_bh = tl.program_id(0)   # 0 .. BHQ-1 (B*Hq)
    pid_s  = tl.program_id(1)   # tiles along S

    offs_s = pid_s * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_s = offs_s < S
    offs_d = tl.arange(0, D)

    kv_index = pid_bh // GROUP

    q_base  = Q_ptr  + pid_bh * D
    k_base  = K_ptr  + kv_index * (S * D)
    sk_base = SK_ptr + kv_index * (S * (D // BLK))
    out_base= Out_ptr+ pid_bh * S

    q = tl.load(q_base + offs_d, mask=offs_d < D, other=0).to(tl.float16)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for d in range(0, D, CHUNK):
        k_tile = tl.load(
            k_base + offs_s[:, None] * D + (d + tl.arange(0, CHUNK))[None, :],
            mask=mask_s[:, None] & ((d + tl.arange(0, CHUNK))[None, :] < D),
            other=0,
        ).to(tl.int8)

        scale_idx = d // BLK
        s = tl.load(
            sk_base + offs_s * (D // BLK) + scale_idx,
            mask=mask_s,
            other=0,
        ).to(tl.float16)[:, None]

        kf = k_tile.to(tl.float16) * s
        q_chunk = q[d : d + CHUNK]
        acc += tl.sum(kf * q_chunk[None, :], axis=1)

    tl.store(out_base + offs_s, acc, mask=mask_s)


@triton.jit
def pv_int8_matmul_kernel_batched(
    P_ptr,          # fp16/bf16 [B*Hq, S]
    V_ptr,          # int8      [B*Hkv, S, D]
    SV_ptr,         # fp16/bf16 [B*Hkv, S, D//BLK]
    Out_ptr,        # fp16/bf16 [B*Hq, D]
    BHQ: tl.constexpr,
    BHK: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid_bh = tl.program_id(0)   # 0 .. BHQ-1 (B*Hq)
    pid_d  = tl.program_id(1)   # tiles along D

    d0 = pid_d * CHUNK
    offs_d = d0 + tl.arange(0, CHUNK)
    mask_d = offs_d < D

    kv_index = pid_bh // GROUP

    p_base  = P_ptr  + pid_bh * S
    v_base  = V_ptr  + kv_index * (S * D)
    sv_base = SV_ptr + kv_index * (S * (D // BLK))
    out_base= Out_ptr+ pid_bh * D

    acc = tl.zeros((CHUNK,), dtype=tl.float32)

    for s0 in range(0, S, BLOCK_N):
        offs_s = s0 + tl.arange(0, BLOCK_N)
        mask_s = offs_s < S

        p = tl.load(p_base + offs_s, mask=mask_s, other=0).to(tl.float16)[:, None]

        v_tile = tl.load(
            v_base + offs_s[:, None] * D + offs_d[None, :],
            mask=mask_s[:, None] & mask_d[None, :],
            other=0,
        ).to(tl.int8)

        scale_idx = (offs_d // BLK)
        sv = tl.load(
            sv_base + offs_s[:, None] * (D // BLK) + scale_idx[None, :],
            mask=mask_s[:, None] & (scale_idx[None, :] < (D // BLK)),
            other=0,
        ).to(tl.float16)

        vf = v_tile.to(tl.float16) * sv
        acc += tl.sum(vf * p, axis=0)

    tl.store(out_base + offs_d, acc.to(tl.float16), mask=mask_d)


@torch.no_grad()
def quant_int8_sdpa_decode_batched(
    q: Tensor,            # [B, H_q, 1, D] fp16/bf16
    Kq: Tensor,           # [L, B, H_kv, S, D] int8
    Vq: Tensor,           # [L, B, H_kv, S, D] int8
    SK: Tensor,           # [L, B, H_kv, S, D//BLK] fp16/bf16
    SV: Tensor,           # [L, B, H_kv, S, D//BLK]
    layer_id: int,
    kv_seq_lens: Tensor | list[int],   # length B
    attn_scale: float,                 # usually 1/sqrt(D)
    causal: bool = True,
    BLK: int = 64,
) -> Tensor:
    assert q.dim() == 4 and q.size(2) == 1, "q must be [B, H_q, 1, D]"
    B, Hq, _, D = q.shape
    L, Bc, Hkv, S, Dk = Kq.shape
    assert B == Bc and D == Dk and 0 <= layer_id < L
    device = q.device
    dtype = q.dtype
    assert device.type == "cuda", "This implementation expects CUDA/ROCm device"

    q2 = q.view(B, Hq, D).contiguous()
    Q_mat = q2.view(B * Hq, D)
    K_head = Kq[layer_id].view(B * Hkv, S, D)
    V_head = Vq[layer_id].view(B * Hkv, S, D)
    SK_head= SK[layer_id].view(B * Hkv, S, D // BLK)
    SV_head= SV[layer_id].view(B * Hkv, S, D // BLK)

    assert (Hq % Hkv) == 0, "Only GQA with integer multiple is supported"
    GROUP = Hq // Hkv
    BHQ = B * Hq
    BHK = B * Hkv

    if isinstance(kv_seq_lens, list):
        kv_seq_lens = torch.tensor(kv_seq_lens, device=device, dtype=torch.int32)
    assert kv_seq_lens.shape == (B,)

    # Expand to [B, Hq] then flatten to [B*Hq]
    S_eff_bh = kv_seq_lens[:, None].expand(B, Hq).reshape(-1)

    BLOCK_N = 128
    CHUNK = 64
    grid_qk = (BHQ, triton.cdiv(S, BLOCK_N))
    grid_pv = (BHQ, triton.cdiv(D, CHUNK))

    scores = torch.empty((BHQ, S), dtype=torch.float32, device=device)
    qk_int8_matvec_kernel_batched[grid_qk](
        Q_mat, K_head, SK_head, scores,
        BHQ, BHK, S, D, BLK, GROUP, BLOCK_N, CHUNK,
        num_warps=4, num_stages=2,
    )

    # Mask invalid (ragged) positions
    arange_s = torch.arange(S, device=device).view(1, S)
    S_eff_mat = S_eff_bh.view(BHQ, 1)
    invalid = arange_s >= S_eff_mat
    scores.masked_fill_(invalid, float('-inf'))

    if attn_scale is not None:
        scores.mul_(attn_scale)

    maxv = torch.amax(scores, dim=1, keepdim=True)
    probs = torch.softmax(scores - maxv, dim=1).to(dtype)  # [B*Hq, S]

    context_flat = torch.empty((BHQ, D), dtype=dtype, device=device)
    pv_int8_matmul_kernel_batched[grid_pv](
        probs, V_head, SV_head, context_flat,
        BHQ, BHK, S, D, BLK, GROUP, BLOCK_N, CHUNK,
        num_warps=4, num_stages=2,
    )

    context = context_flat.view(B, Hq, D).unsqueeze(2)
    return context
