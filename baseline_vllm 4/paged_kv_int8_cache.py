# paged_kv_int8_cache.py
# MIT License
# INT8 Paged KV cache: block-based, per-(head, pos) scales. ROCm/RTX通用。

from __future__ import annotations
import torch
from torch import Tensor
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class PageTable:
    # 逻辑序列 -> 物理块映射
    block_ids: List[int]         # 每个逻辑 block 对应的物理 block id
    length: int                  # 当前 token 数（逻辑）
    capacity_blocks: int         # 预留块数

class PagedKVInt8:
    """
    分页INT8 KV缓存：
      - 物理存储：按 block 分配，形状 [num_blocks, H, BLOCK, D]（K/V分开）
      - 逻辑序列：由 PageTable 描述（block_ids + length）
    支持多层 L、多 batch B。可选 EMA scale；与原 QuantizedKVCacheInt8 接口尽量接近。
    """
    def __init__(
        self,
        num_layers: int,
        num_seqs: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 128,
        max_blocks: int = 8192,
        device: str = "cuda",
        use_ema: bool = True,
        ema_decay: float = 0.95,
    ):
        self.L = num_layers
        self.B = num_seqs
        self.H = num_kv_heads
        self.D = head_dim
        self.BLOCK = block_size
        self.device = torch.device(device)
        self.use_ema = use_ema
        self.ema_decay = ema_decay

        # 物理池：K/V + scale
        shape = (max_blocks, self.H, self.BLOCK, self.D)
        self.Kq = torch.empty(shape, dtype=torch.int8, device=self.device)
        self.Vq = torch.empty(shape, dtype=torch.int8, device=self.device)
        self.SK = torch.empty((max_blocks, self.H, self.BLOCK, 1), dtype=torch.float32, device=self.device)
        self.SV = torch.empty((max_blocks, self.H, self.BLOCK, 1), dtype=torch.float32, device=self.device)

        # 每层独立的页表集合
        self.tables: List[List[PageTable]] = [
            [PageTable(block_ids=[], length=0, capacity_blocks=0) for _ in range(self.B)]
            for _ in range(self.L)
        ]

        # 简单空闲链表分配器
        self._free: List[int] = list(range(shape[0]))
        # 可选 EMA：为每层、每batch、每head一份
        if self.use_ema:
            self._emaK = torch.ones((self.L, self.B, self.H, 1), device=self.device, dtype=torch.float32)
            self._emaV = torch.ones((self.L, self.B, self.H, 1), device=self.device, dtype=torch.float32)
            self._ema_init = torch.zeros((self.L, self.B), device=self.device, dtype=torch.bool)

    # ---------- 内部：块管理 ----------
    def _alloc_blocks(self, n: int) -> List[int]:
        if len(self._free) < n:
            raise RuntimeError(f"PagedKVInt8: OOM blocks need={n}, free={len(self._free)}")
        out = self._free[-n:]
        del self._free[-n:]
        return out

    def _free_blocks(self, ids: List[int]) -> None:
        self._free.extend(ids)

    # ---------- 公共API ----------
    def ensure_capacity(self, layer: int, batch: int, new_length: int, extra_slack: int = 1):
        """确保逻辑序列长度能容纳 new_length；不足则增配物理块。"""
        tab = self.tables[layer][batch]
        needed_blocks = (new_length + self.BLOCK - 1) // self.BLOCK
        if needed_blocks <= tab.capacity_blocks:
            tab.length = new_length
            return
        add = needed_blocks - tab.capacity_blocks + extra_slack
        new_ids = self._alloc_blocks(add)
        tab.block_ids.extend(new_ids)
        tab.capacity_blocks += add
        tab.length = new_length

    def reset_seq(self, layer: int, batch: int):
        """释放该层该batch的所有块。"""
        tab = self.tables[layer][batch]
        if tab.block_ids:
            self._free_blocks(tab.block_ids)
        tab.block_ids = []
        tab.length = 0
        tab.capacity_blocks = 0
        if self.use_ema:
            self._ema_init[layer, batch] = False
            self._emaK[layer, batch].fill_(1.0)
            self._emaV[layer, batch].fill_(1.0)

    def write_token(self, layer: int, batch: int, pos: int, K_f: Tensor, V_f: Tensor):
        """
        写入单 token 的 K/V（已RoPE）。K_f, V_f: [H, D] 或 [1,H,1,D]。
        """
        if K_f.dim() == 4:  # [1,H,1,D]
            K_f = K_f[0, :, 0, :].contiguous()
            V_f = V_f[0, :, 0, :].contiguous()
        elif K_f.dim() == 3:  # [H,1,D]
            K_f = K_f[:, 0, :].contiguous()
            V_f = V_f[:, 0, :].contiguous()
        elif K_f.dim() != 2:
            raise ValueError(f"Unexpected KV shape {K_f.shape}")

        assert K_f.shape == (self.H, self.D)
        assert V_f.shape == (self.H, self.D)

        need_len = pos + 1
        self.ensure_capacity(layer, batch, need_len)

        # 计算所在物理块与块内偏移
        blk_idx = pos // self.BLOCK
        off = pos % self.BLOCK
        phys = self.tables[layer][batch].block_ids[blk_idx]

        # EMA scale
        if self.use_ema:
            if not self._ema_init[layer, batch]:
                sK = K_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                sV = V_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
                self._emaK[layer, batch] = sK
                self._emaV[layer, batch] = sV
                self._ema_init[layer, batch] = True
            else:
                decay = self.ema_decay
                self._emaK[layer, batch] = decay * self._emaK[layer, batch] + (1 - decay) * K_f.abs().amax(dim=-1, keepdim=True)
                self._emaV[layer, batch] = decay * self._emaV[layer, batch] + (1 - decay) * V_f.abs().amax(dim=-1, keepdim=True)

            sK = self._emaK[layer, batch]
            sV = self._emaV[layer, batch]
        else:
            sK = K_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            sV = V_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)

        Kq = torch.clamp((K_f / sK).round_(), min=-128, max=127).to(torch.int8)
        Vq = torch.clamp((V_f / sV).round_(), min=-128, max=127).to(torch.int8)

        self.Kq[phys, :, off, :] = Kq
        self.Vq[phys, :, off, :] = Vq
        self.SK[phys, :, off, :] = sK
        self.SV[phys, :, off, :] = sV

    def export_page_view(self, layer: int, batch: int) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        返回该层该batch的“页视图”：
          - block_ids: [num_blocks] int32
          - Kq, Vq: [num_blocks, H, BLOCK, D] int8（*不是*裁剪后的长度）
          - SK, SV: [num_blocks, H, BLOCK, 1] fp32
          - length: int
        注意：kernel 需用 length 截断最后一块的有效 token 数。
        """
        tab = self.tables[layer][batch]
        if tab.capacity_blocks == 0:
            # 返回空视图
            empty = torch.empty(0, dtype=torch.int32, device=self.device)
            return empty, self.Kq[:0], self.Vq[:0], self.SK[:0], self.SV[:0], 0
        block_ids = torch.tensor(tab.block_ids, dtype=torch.int32, device=self.device)
        return block_ids, self.Kq[block_ids], self.Vq[block_ids], self.SK[block_ids], self.SV[block_ids], tab.length

