# sdpa_int8_paged.py
# MIT License
import torch
from torch import Tensor
from typing import Tuple

@torch.no_grad()
def sdpa_int8_paged_forward(
    q: Tensor,                     # [B, Hq, 1, D] or [Hq, D]
    k_pages: Tensor, v_pages: Tensor,   # [Nb, Hk, BLOCK, D] int8
    sk_pages: Tensor, sv_pages: Tensor, # [Nb, Hk, BLOCK, 1] fp32
    block_ids: Tensor,             # [Nb] int32
    length: int,                   # 有效 token 总数
    block_size: int,
    attn_scale: float,
):
    """
    参考实现（纯torch）：把页展开成前 T=length 的连续 view 再算注意力。
    性能版可改为 Triton kernel：page-aware 读取。
    """
    # 统一到 [Hq, D]
    if q.dim() == 4:
        q = q[:, :, 0, :].contiguous()  # [B,Hq,1,D] -> 取B=1
        assert q.size(0) == 1, "this reference only supports B==1 for decode step"
        q = q[0]
    elif q.dim() == 2:
        pass
    else:
        raise ValueError("q shape must be [H,D] or [B,H,1,D]")

    Hk, D = k_pages.size(1), k_pages.size(-1)
    # 把前 length 个 token 收集成 [Hk, T, D]
    Nb = block_ids.numel()
    T = length
    if T == 0:
        return torch.zeros_like(q).unsqueeze(1)  # [Hq,1,D]

    # 先解量化到 fp16/fp32（简化版）
    kf = (k_pages.float() * sk_pages).view(Nb, Hk, block_size, D)
    vf = (v_pages.float() * sv_pages).view(Nb, Hk, block_size, D)
    kf = kf.view(Nb*block_size, Hk, D)[:T].transpose(0,1).contiguous()  # [Hk,T,D]
    vf = vf.view(Nb*block_size, Hk, D)[:T].transpose(0,1).contiguous()  # [Hk,T,D]

    # 注意力：q:[Hq,D], kf/vf:[Hk,T,D]（假设分组等已处理）
    attn = torch.einsum("hd,htd->ht", q, kf) * attn_scale  # [Hq,T] 假设 Hq==Hk
    p = torch.softmax(attn, dim=-1)                        # [Hq,T]
    out = torch.einsum("ht,htd->hd", p, vf)               # [Hq,D]
    return out.unsqueeze(1)                                # [Hq,1,D]
