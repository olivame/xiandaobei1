# tensor_parallel.py
# MIT License
from __future__ import annotations
import torch
import torch.nn as nn
import torch.distributed as dist

def _get_tp_world():
    if not dist.is_available() or not dist.is_initialized():
        return 1, 0
    world = dist.get_world_size()
    rank = dist.get_rank()
    return world, rank

class ColumnParallelLinear(nn.Module):
    """
    y = x @ W^T + b, 列切 W: [out, in] -> 每卡 out/tp 块
    前向需要 AllGather 拼回完整 y（或下游接受分片）。
    """
    def __init__(self, in_features, out_features, bias=True, gather_output=True, dtype=None, device=None):
        super().__init__()
        tp, tp_rank = _get_tp_world()
        assert out_features % tp == 0, "out must be divisible by TP"
        self.out_per = out_features // tp
        self.gather_output = gather_output
        self.weight = nn.Parameter(torch.empty(self.out_per, in_features, dtype=dtype, device=device))
        self.bias = nn.Parameter(torch.empty(self.out_per, dtype=dtype, device=device)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = in_features
            bound = 1 / fan_in**0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x: [..., in]
        y_local = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            y_local = y_local + self.bias
        if not self.gather_output:
            return y_local
        # gather
        if dist.is_initialized() and dist.get_world_size() > 1:
            outputs = [torch.empty_like(y_local) for _ in range(dist.get_world_size())]
            dist.all_gather(outputs, y_local.contiguous())
            return torch.cat(outputs, dim=-1)
        else:
            return y_local

class RowParallelLinear(nn.Module):
    """
    y = x @ W^T, 行切 W: [out, in] -> 每卡 in/tp
    需要先 AllGather x 或者 AllReduce 部分 y。
    这里采用：x 本地部分乘 W^T 得 y_partial，然后 AllReduce 求和。
    """
    def __init__(self, in_features, out_features, bias=True, dtype=None, device=None):
        super().__init__()
        tp, tp_rank = _get_tp_world()
        assert in_features % tp == 0, "in must be divisible by TP"
        self.in_per = in_features // tp
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per, dtype=dtype, device=device))
        self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype, device=device)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = in_features
            bound = 1 / fan_in**0.5
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_sharded):
        # x_sharded: [..., in_per]（调用方需预先把 x 切好传进来）
        y_partial = torch.matmul(x_sharded, self.weight.t())  # [..., out]
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(y_partial, op=dist.ReduceOp.SUM)
        if self.bias is not None:
            y_partial = y_partial + self.bias
        return y_partial

