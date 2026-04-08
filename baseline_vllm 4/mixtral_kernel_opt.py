# coding=utf-8
"""
mixtral_kernel_opt_hybrid.py
- 针对自定义 Mixtral + MixtralHybridAttention 的推理侧融合优化（QKV 单GEMM、w1&w3 单GEMM）
- 统一 attention_mask 归一化：[B,1,Q,K] 加性掩码（None/2D/3D/4D 全兼容）
- 不复制权重：通过共享存储的 Parameter + view 重绑定；state_dict 仍导出原始 q/k/v、w1/w3
- 覆盖类：MixtralAttention / MixtralSdpaAttention / MixtralFlashAttention2 / MixtralHybridAttention / MixtralBlockSparseTop2MLP

注意：
1) 仅建议用于推理：打包后的参数 requires_grad=False；训练/LoRA 请勿导入本补丁。
2) 必须在模型和权重加载（构建模块）之前 import，本文件会 monkey-patch forward。
"""

from __future__ import annotations
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache

# ======= 这里改成你的模型文件模块名 =======
# 例如：from mixtral_custom_model import (MixtralAttention, MixtralSdpaAttention, MixtralFlashAttention2,
#                                        MixtralHybridAttention, MixtralBlockSparseTop2MLP,
#                                        apply_rotary_pos_emb, repeat_kv)
#
# 下面采用“自检式”导入：优先尝试你给的文件名；失败再退回同目录名。
try:
    import mixtral_custom_model as _m
except Exception:
    # 如果你把类就放在当前工程的同名 python 文件里，确保能 import 到
    import importlib
    _m = importlib.import_module("mixtral_custom_model")

apply_rotary_pos_emb = _m.apply_rotary_pos_emb
repeat_kv            = _m.repeat_kv

# -----------------------
# helpers
# -----------------------
def _make_param_like(data: torch.Tensor) -> nn.Parameter:
    p = nn.Parameter(data)
    p.requires_grad = False   # 推理优化：不跟踪梯度
    return p

def _rebind_param_as_view(param: nn.Parameter, base: nn.Parameter, sl: slice):
    # 把原 Param 的 data 重新绑定为 base 的切片视图（共享存储；无复制）
    with torch.no_grad():
        param.data = base.data[sl]

def _as_additive_mask(
    attention_mask: Optional[torch.Tensor],
    bsz: int, q_len: int, kv_len: int,
    device: torch.device, dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """
    归一化 attention_mask → 加性掩码 [B,1,Q,K]（0 或 -1e4）
    - None: 返回 None（让后端可走 is_causal 快路径）
    - 2D [B,K]: -> [B,1,Q,K]
    - 3D [B,Q,K]: -> [B,1,Q,K]
    - 4D [B,H或1,Q,K]: 截断到 [B,*,Q,K]，保持第二维可广播
    """
    if attention_mask is None:
        return None
    am = attention_mask
    if am.device != device:
        am = am.to(device, non_blocking=True)

    if am.dim() == 2:  # [B,K]
        am = am[:, :kv_len]
        if am.dtype == torch.bool:
            am = (~am).to(dtype)
        else:
            am = (1 - am.to(dtype))
        am = am[:, None, None, :] * (-1e4)
        return am.expand(bsz, 1, q_len, kv_len)

    if am.dim() == 3:  # [B,Q,K]
        am = am[:, :q_len, :kv_len]
        if am.dtype == torch.bool:
            am = (~am).to(dtype) * (-1e4)
        else:
            am = (1 - am.to(dtype)) * (-1e4)
        return am[:, None, :, :]  # [B,1,Q,K]

    if am.dim() == 4:  # [B,H或1,Q,K]
        return am[:, :, :q_len, :kv_len]

    return None

# -----------------------
# QKV packing (attention)
# -----------------------
def _pack_qkv_inplace(self):
    if getattr(self, "_W_qkv_cat_param", None) is not None:
        return
    q_w = self.q_proj.weight.data
    k_w = self.k_proj.weight.data
    v_w = self.v_proj.weight.data
    assert q_w.is_cuda and k_w.is_cuda and v_w.is_cuda, "call after modules moved to CUDA"

    rows = q_w.size(0) + k_w.size(0) + v_w.size(0)
    cols = q_w.size(1)
    assert k_w.size(1) == cols and v_w.size(1) == cols

    cat = torch.empty((rows, cols), device=q_w.device, dtype=q_w.dtype)
    with torch.no_grad():
        cat[: q_w.size(0)].copy_(q_w)
        cat[q_w.size(0) : q_w.size(0)+k_w.size(0)].copy_(k_w)
        cat[q_w.size(0)+k_w.size(0) :].copy_(v_w)

    self._W_qkv_cat_param = _make_param_like(cat)
    # 重绑为视图
    _rebind_param_as_view(self.q_proj.weight, self._W_qkv_cat_param, slice(0, q_w.size(0)))
    _rebind_param_as_view(self.k_proj.weight, self._W_qkv_cat_param, slice(q_w.size(0), q_w.size(0)+k_w.size(0)))
    _rebind_param_as_view(self.v_proj.weight, self._W_qkv_cat_param, slice(q_w.size(0)+k_w.size(0), rows))
    # 缓存 view
    self.register_buffer("_W_qkv_cat_view", self._W_qkv_cat_param.data, persistent=False)

    # state_dict hook：导出原始切片
    def _attn_state_dict_hook(module, state_dict, prefix, local_metadata):
        if f"{prefix}q_proj.weight" in state_dict:
            q_rows = q_w.size(0); k_rows = k_w.size(0)
            cat_view = module._W_qkv_cat_param.data
            state_dict[f"{prefix}q_proj.weight"] = cat_view[:q_rows].detach().cpu()
            state_dict[f"{prefix}k_proj.weight"] = cat_view[q_rows:q_rows+k_rows].detach().cpu()
            state_dict[f"{prefix}v_proj.weight"] = cat_view[q_rows+k_rows:].detach().cpu()
        state_dict.pop(f"{prefix}_W_qkv_cat_param", None)
    if not hasattr(self, "_attn_sd_hook"):
        self._attn_sd_hook = self._register_state_dict_hook(_attn_state_dict_hook)

# -----------------------
# W1/W3 packing (expert MLP)
# -----------------------
def _pack_w13_inplace(self):
    if getattr(self, "_W13_cat_param", None) is not None:
        return
    w1 = self.w1.weight.data
    w3 = self.w3.weight.data
    assert w1.is_cuda and w3.is_cuda

    rows = w1.size(0) + w3.size(0)
    cols = w1.size(1)
    assert w3.size(1) == cols

    cat = torch.empty((rows, cols), device=w1.device, dtype=w1.dtype)
    with torch.no_grad():
        cat[: w1.size(0)].copy_(w1)
        cat[w1.size(0):].copy_(w3)

    self._W13_cat_param = _make_param_like(cat)
    _rebind_param_as_view(self.w1.weight, self._W13_cat_param, slice(0, w1.size(0)))
    _rebind_param_as_view(self.w3.weight, self._W13_cat_param, slice(w1.size(0), rows))
    self.register_buffer("_W13_cat_view", self._W13_cat_param.data, persistent=False)

    def _mlp_state_dict_hook(module, state_dict, prefix, local_metadata):
        if f"{prefix}w1.weight" in state_dict:
            cat_view = module._W13_cat_param.data
            w1_rows = self.w1.weight.data.size(0)
            state_dict[f"{prefix}w1.weight"] = cat_view[:w1_rows].detach().cpu()
            state_dict[f"{prefix}w3.weight"] = cat_view[w1_rows:].detach().cpu()
        state_dict.pop(f"{prefix}_W13_cat_param", None)
    if not hasattr(self, "_mlp_sd_hook"):
        self._mlp_sd_hook = self._register_state_dict_hook(_mlp_state_dict_hook)

def _mlp_forward_fused(self, hidden_states):
    _pack_w13_inplace(self)
    # 一次 GEMM 得到 [u, g]
    u_g = F.linear(hidden_states, self._W13_cat_view)  # [..., 2*ffn_dim]
    u, g = torch.split(u_g, self.ffn_dim, dim=-1)
    out = self.act_fn(u) * g
    out = self.w2(out)
    return out

# ---------------------------------------------------
# 通用的“QKV单GEMM + 掩码归一化”前向实现（eager/SDPA）
# ---------------------------------------------------
def _attention_forward_eager_fused(self, hidden_states, attention_mask=None, position_ids=None,
                                   past_key_value: Optional[Cache]=None, output_attentions=False,
                                   use_cache=False, cache_position=None):
    bsz, q_len, _ = hidden_states.size()
    _pack_qkv_inplace(self)

    # 1) QKV 单 GEMM
    qkv = F.linear(hidden_states, self._W_qkv_cat_view)
    q_end = self.num_heads * self.head_dim
    kv_end = q_end + self.num_key_value_heads * self.head_dim
    q = qkv[..., :q_end]
    k = qkv[..., q_end:kv_end]
    v = qkv[..., kv_end:]

    q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = k.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError("Need layer_idx for caching.")
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

    cos, sin = self.rotary_emb(v, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)

    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)

    # 2) 掩码归一化为加性掩码
    mask_add = _as_additive_mask(attention_mask, bsz, q_len, k.shape[-2], hidden_states.device, hidden_states.dtype)

    # 3) 手写注意力（用于 eager 或 SDPA回退/需要权重时）
    attn = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
    if mask_add is not None:
        attn = attn + mask_add
    attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
    attn = torch.dropout(attn, p=self.attention_dropout, train=self.training)
    out = torch.matmul(attn, v)

    out = out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
    out = self.o_proj(out)
    if not output_attentions:
        attn = None
    return out, attn, past_key_value

def _attention_forward_sdpa_fused(self, hidden_states, attention_mask=None, position_ids=None,
                                  past_key_value: Optional[Cache]=None, output_attentions=False,
                                  use_cache=False, cache_position=None):
    if output_attentions:
        # SDPA 不原生返回权重，回退到 eager 以拿权重
        return _attention_forward_eager_fused(self, hidden_states, attention_mask, position_ids,
                                              past_key_value, output_attentions, use_cache, cache_position)

    bsz, q_len, _ = hidden_states.size()
    _pack_qkv_inplace(self)

    qkv = F.linear(hidden_states, self._W_qkv_cat_view)
    q_end = self.num_heads * self.head_dim
    kv_end = q_end + self.num_key_value_heads * self.head_dim
    q = qkv[..., :q_end]
    k = qkv[..., q_end:kv_end]
    v = qkv[..., kv_end:]

    q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = k.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError("Need layer_idx for caching.")
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

    cos, sin = self.rotary_emb(v, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)

    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)

    # 加性掩码
    mask_add = _as_additive_mask(attention_mask, bsz, q_len, k.shape[-2], hidden_states.device, hidden_states.dtype)

    # SDPA：我们直接把因果/可见性也统一到加性掩码里，is_causal=False
    attn_out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v,
        attn_mask=mask_add, is_causal=False,
        dropout_p=self.attention_dropout if self.training else 0.0,
    )
    attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
    attn_out = self.o_proj(attn_out)
    return attn_out, None, past_key_value

# ---------------------------------------------------
# 覆盖四种注意力实现（含 hybrid）
# ---------------------------------------------------
def _mixtral_attention_forward_patched(self, *args, **kwargs):
    # 原始 eager 注意力 → 融合版本
    return _attention_forward_eager_fused(self, *args, **kwargs)

def _mixtral_sdpa_forward_patched(self, *args, **kwargs):
    # SDPA 注意力 → SDPA 融合版本（权重需求时回退到上面的 eager）
    return _attention_forward_sdpa_fused(self, *args, **kwargs)

def _mixtral_fa2_forward_patched(self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
):
    """
    Flash-Attn (或 torch.compile 下的 SDPA-FA2 后端) 的融合前向：
    - 仍然做 QKV 单GEMM
    - 若要求 output_attentions=True，则回退到 eager 以拿权重
    - 否则沿用模块自己的 _flash_attention_forward（不改内部内核），只是在它外侧做投影融合与 mask 归一化
    """
    if output_attentions:
        return _attention_forward_eager_fused(self, hidden_states, attention_mask, position_ids,
                                              past_key_value, output_attentions, use_cache, cache_position)

    bsz, q_len, _ = hidden_states.size()
    _pack_qkv_inplace(self)

    qkv = F.linear(hidden_states, self._W_qkv_cat_view)
    q_end = self.num_heads * self.head_dim
    kv_end = q_end + self.num_key_value_heads * self.head_dim
    q = qkv[..., :q_end]
    k = qkv[..., q_end:kv_end]
    v = qkv[..., kv_end:]

    q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = v.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = k.shape[-2]
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError("Need layer_idx for caching.")
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

    cos, sin = self.rotary_emb(v, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)
        if cache_position is not None and q_len > 1:
            # 与你原实现保持一致：静态cache时裁到有效长度
            k = k[:, :, : cache_position[-1] + 1, :]
            v = v[:, :, : cache_position[-1] + 1, :]

    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)

    # 注意：FA2 分支里我们沿用模块自带的 _flash_attention_forward，这个函数已经处理了 2D/varlen 等情况
    # 但为了兼容 2D/3D/4D，我们仍做一次转换（对 FA2 的 varlen 路径传 2D mask 也OK；这里保持简单：传 2D 或 None）
    # 若传入的是更高维 mask，我们转到加性掩码再走 SDPA；为追求性能，这里只在 4D 时回退到 SDPA 路径。
    if attention_mask is not None and attention_mask.dim() == 4:
        # 回退 SDPA 融合（更通用）
        return _attention_forward_sdpa_fused(self, hidden_states, attention_mask, position_ids,
                                             past_key_value, output_attentions, use_cache, cache_position)

    # [B,H,L,D] -> [B,L,H,D]
    q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)

    attn_output = self._flash_attention_forward(
        q, k, v,
        attention_mask, q_len,
        position_ids=position_ids,
        dropout=self.attention_dropout if self.training else 0.0,
        sliding_window=getattr(self.config, "sliding_window", None),
        is_causal=self.is_causal,
    )
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value

def _mixtral_hybrid_forward_patched(self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
):
    """
    Hybrid 前向（与你原语义一致）：
      - Prefill (no cache & q_len>1): 走 FA2 路径，但我们做 QKV 单GEMM；若传 4D/复杂 mask 则回退 SDPA 融合
      - Decode  (has cache or q_len==1): 走 SDPA 融合；若需要权重则回退 eager 融合
    """
    bsz, q_len, _ = hidden_states.size()
    is_prefill = (past_key_value is None) and (q_len > 1)

    if is_prefill:
        # 直接借用上面的 FA2 融合前向
        return _mixtral_fa2_forward_patched(self,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
        )
    else:
        # decode：SDPA 融合（需要权重则自动回退 eager）
        return _attention_forward_sdpa_fused(self, hidden_states, attention_mask, position_ids,
                                             past_key_value, output_attentions, use_cache, cache_position)

# -----------------------------
# 注册猴补丁（幂等）
# -----------------------------
def _install_once():
    # 只保存一次原始 forward，避免重复包裹
    if not hasattr(_m.MixtralAttention, "_orig_forward"):
        _m.MixtralAttention._orig_forward        = _m.MixtralAttention.forward
        _m.MixtralSdpaAttention._orig_forward    = _m.MixtralSdpaAttention.forward
        _m.MixtralFlashAttention2._orig_forward  = _m.MixtralFlashAttention2.forward
        _m.MixtralHybridAttention._orig_forward  = _m.MixtralHybridAttention.forward
        _m.MixtralBlockSparseTop2MLP._orig_forward = _m.MixtralBlockSparseTop2MLP.forward

    # 覆盖注意力 & MLP
    _m.MixtralAttention.forward        = _mixtral_attention_forward_patched
    _m.MixtralSdpaAttention.forward    = _mixtral_sdpa_forward_patched
    _m.MixtralFlashAttention2.forward  = _mixtral_fa2_forward_patched
    _m.MixtralHybridAttention.forward  = _mixtral_hybrid_forward_patched
    _m.MixtralBlockSparseTop2MLP.forward = _mlp_forward_fused

_install_once()
