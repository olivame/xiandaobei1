
from __future__ import annotations
import math
import torch
from torch import nn
from kv_int8_cache import QuantizedKVCacheInt8, quantize_write_kv_int8
from sdpa_int8_triton import quant_int8_sdpa_decode_batched

DTYPE = torch.bfloat16

class INT8KVRuntime:
    def __init__(self, model: nn.Module, batch_size: int, n_layers: int,
                 n_kv_heads: int, head_dim: int, max_seq_len: int, kv_blk: int = 64):
        device = next(model.parameters()).device
        self.cache = QuantizedKVCacheInt8(
            n_layers=n_layers,
            batch_size=batch_size,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            head_dim=head_dim,
            blk=kv_blk,
            device=device,
            scale_dtype=DTYPE,
            use_ema=True, ema_alpha=0.9,
        )
        self.kv_seq_lens = [0 for _ in range(batch_size)]

    @torch.no_grad()
    def hook_quantize_write_kv(self, layer_id: int, batch_id: int, pos: int,
                               K_f: torch.Tensor, V_f: torch.Tensor):
        quantize_write_kv_int8(self.cache, layer_id, batch_id, pos, K_f, V_f)
        self.kv_seq_lens[batch_id] = max(self.kv_seq_lens[batch_id], pos + 1)

    @torch.no_grad()
    def hook_int8_sdpa(self, layer_id: int, q: torch.Tensor) -> torch.Tensor:
        return quant_int8_sdpa_decode_batched(
            q=q, Kq=self.cache.Kq, Vq=self.cache.Vq, SK=self.cache.SK, SV=self.cache.SV,
            layer_id=layer_id, kv_seq_lens=self.kv_seq_lens,
            attn_scale=1.0 / math.sqrt(q.size(-1)), causal=True, BLK=self.cache.BLK,
        )
