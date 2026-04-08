# communication_optimizer.py
# 双卡间通信优化和内存管理

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import time
from contextlib import contextmanager

class CommunicationOptimizer:
    """通信优化器"""
    
    def __init__(self, device_map: Dict[str, int]):
        self.device_map = device_map
        self.num_devices = len(set(device_map.values()))
        
        # CUDA流管理
        self.streams = {}
        self._setup_streams()
        
        # 通信统计
        self.comm_stats = {
            'total_transfers': 0,
            'total_bytes': 0,
            'total_time': 0.0,
            'avg_bandwidth': 0.0
        }
        
        # 内存池
        self.memory_pools = {}
        self._setup_memory_pools()
    
    def _setup_streams(self):
        """设置CUDA流"""
        for device_id in range(self.num_devices):
            device = torch.device(f"cuda:{device_id}")
            self.streams[device_id] = {
                'compute': torch.cuda.Stream(device),
                'comm': torch.cuda.Stream(device),
                'memcpy': torch.cuda.Stream(device)
            }
    
    def _setup_memory_pools(self):
        """设置内存池"""
        for device_id in range(self.num_devices):
            device = torch.device(f"cuda:{device_id}")
            # 预分配内存池
            self.memory_pools[device_id] = {
                'small': [],    # 小张量池
                'medium': [],   # 中等张量池
                'large': []     # 大张量池
            }
    
    @contextmanager
    def async_transfer(self, tensor: torch.Tensor, target_device: torch.device):
        """异步传输上下文管理器"""
        source_device = tensor.device
        if source_device == target_device:
            yield tensor
            return
        
        start_time = time.time()
        
        # 使用专用通信流
        comm_stream = self.streams[source_device.index]['comm']
        with torch.cuda.stream(comm_stream):
            # 异步传输
            transferred_tensor = tensor.to(target_device, non_blocking=True)
        
        # 同步通信流
        comm_stream.synchronize()
        
        # 更新统计
        transfer_time = time.time() - start_time
        bytes_transferred = tensor.numel() * tensor.element_size()
        
        self.comm_stats['total_transfers'] += 1
        self.comm_stats['total_bytes'] += bytes_transferred
        self.comm_stats['total_time'] += transfer_time
        self.comm_stats['avg_bandwidth'] = (
            self.comm_stats['total_bytes'] / self.comm_stats['total_time'] / 1024**3  # GB/s
        )
        
        yield transferred_tensor
    
    def overlap_computation_communication(self, 
                                        compute_func,
                                        transfer_tensors: List[Tuple[torch.Tensor, torch.device]]):
        """重叠计算和通信"""
        device = torch.device("cuda:0")  # 假设在GPU 0上计算
        
        # 启动异步传输
        transferred_tensors = []
        comm_stream = self.streams[device.index]['comm']
        
        with torch.cuda.stream(comm_stream):
            for tensor, target_device in transfer_tensors:
                transferred = tensor.to(target_device, non_blocking=True)
                transferred_tensors.append(transferred)
        
        # 执行计算（与传输重叠）
        compute_stream = self.streams[device.index]['compute']
        with torch.cuda.stream(compute_stream):
            result = compute_func()
        
        # 同步所有流
        comm_stream.synchronize()
        compute_stream.synchronize()
        
        return result, transferred_tensors
    
    def batch_transfer(self, tensor_batches: List[torch.Tensor], 
                      target_devices: List[torch.device]):
        """批量传输优化"""
        # 按目标设备分组
        device_groups = {}
        for tensor, device in zip(tensor_batches, target_devices):
            if device not in device_groups:
                device_groups[device] = []
            device_groups[device].append(tensor)
        
        # 并行传输到不同设备
        results = {}
        for target_device, tensors in device_groups.items():
            # 使用专用流传输到每个设备
            comm_stream = self.streams[target_device.index]['comm']
            with torch.cuda.stream(comm_stream):
                transferred = [t.to(target_device, non_blocking=True) for t in tensors]
                results[target_device] = transferred
        
        # 同步所有流
        for stream_group in self.streams.values():
            stream_group['comm'].synchronize()
        
        return results

class MemoryManager:
    """双卡内存管理器"""
    
    def __init__(self, device_map: Dict[str, int]):
        self.device_map = device_map
        self.num_devices = len(set(device_map.values()))
        
        # 内存统计
        self.memory_stats = {}
        self._init_memory_stats()
        
        # 内存池
        self.kv_cache_pools = {}
        self._setup_kv_cache_pools()
    
    def _init_memory_stats(self):
        """初始化内存统计"""
        for device_id in range(self.num_devices):
            device = torch.device(f"cuda:{device_id}")
            self.memory_stats[device_id] = {
                'allocated': 0,
                'reserved': 0,
                'peak_allocated': 0,
                'peak_reserved': 0
            }
    
    def _setup_kv_cache_pools(self):
        """设置KV Cache内存池"""
        for device_id in range(self.num_devices):
            device = torch.device(f"cuda:{device_id}")
            # 预分配KV Cache内存
            # 根据Mixtral 8x7B的参数估算
            self.kv_cache_pools[device_id] = self._allocate_kv_cache_memory(device)
    
    def _allocate_kv_cache_memory(self, device: torch.device):
        """为KV Cache预分配内存"""
        # Mixtral 8x7B参数估算
        batch_size = 8
        max_seq_len = 4096
        num_layers = 32
        num_kv_heads = 32  # 假设
        head_dim = 128
        
        # 每层KV Cache大小
        kv_size_per_layer = batch_size * max_seq_len * num_kv_heads * head_dim
        
        # 预分配内存池
        memory_pool = {
            'k_cache': torch.empty(
                (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
                dtype=torch.bfloat16,
                device=device
            ),
            'v_cache': torch.empty(
                (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
                dtype=torch.bfloat16,
                device=device
            )
        }
        
        return memory_pool
    
    def get_kv_cache_slice(self, device_id: int, layer_id: int, 
                          batch_id: int, seq_len: int):
        """获取KV Cache切片"""
        device = torch.device(f"cuda:{device_id}")
        pool = self.kv_cache_pools[device_id]
        
        # 返回预分配的切片
        k_slice = pool['k_cache'][layer_id, batch_id, :, :seq_len, :]
        v_slice = pool['v_cache'][layer_id, batch_id, :, :seq_len, :]
        
        return k_slice, v_slice
    
    def update_memory_stats(self):
        """更新内存统计"""
        for device_id in range(self.num_devices):
            device = torch.device(f"cuda:{device_id}")
            
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            
            stats = self.memory_stats[device_id]
            stats['allocated'] = allocated
            stats['reserved'] = reserved
            stats['peak_allocated'] = max(stats['peak_allocated'], allocated)
            stats['peak_reserved'] = max(stats['peak_reserved'], reserved)
    
    def get_memory_usage(self) -> Dict[str, float]:
        """获取内存使用情况（GB）"""
        self.update_memory_stats()
        
        usage = {}
        for device_id, stats in self.memory_stats.items():
            usage[f'gpu_{device_id}_allocated'] = stats['allocated'] / 1024**3
            usage[f'gpu_{device_id}_reserved'] = stats['reserved'] / 1024**3
            usage[f'gpu_{device_id}_peak_allocated'] = stats['peak_allocated'] / 1024**3
            usage[f'gpu_{device_id}_peak_reserved'] = stats['peak_reserved'] / 1024**3
        
        return usage
    
    def optimize_memory_layout(self, model: nn.Module):
        """优化内存布局"""
        # 1. 确保张量在正确的设备上
        for name, param in model.named_parameters():
            if name in self.device_map:
                target_device = torch.device(f"cuda:{self.device_map[name]}")
                if param.device != target_device:
                    param.data = param.data.to(target_device)
        
        # 2. 清理缓存
        torch.cuda.empty_cache()
        
        # 3. 预分配KV Cache
        self._preallocate_kv_caches(model)
    
    def _preallocate_kv_caches(self, model: nn.Module):
        """预分配KV Cache"""
        # 为每个注意力层预分配KV Cache
        for layer_id, layer in enumerate(model.model.layers):
            if hasattr(layer, 'self_attn'):
                device_id = layer_id % self.num_devices
                # 这里可以设置预分配的KV Cache
                pass

class PipelineMemoryOptimizer:
    """流水线内存优化器"""
    
    def __init__(self, device_map: Dict[str, int]):
        self.device_map = device_map
        self.comm_optimizer = CommunicationOptimizer(device_map)
        self.memory_manager = MemoryManager(device_map)
        
        # 流水线特定的内存管理
        self.stage_memory_pools = {}
        self._setup_stage_memory_pools()
    
    def _setup_stage_memory_pools(self):
        """设置阶段内存池"""
        for device_id in range(len(set(self.device_map.values()))):
            device = torch.device(f"cuda:{device_id}")
            
            # 为每个流水线阶段预分配内存
            self.stage_memory_pools[device_id] = {
                'hidden_states': torch.empty(
                    (8, 512, 4096),  # batch_size, seq_len, hidden_size
                    dtype=torch.bfloat16,
                    device=device
                ),
                'intermediate': torch.empty(
                    (8, 512, 14336),  # ffn_dim
                    dtype=torch.bfloat16,
                    device=device
                ),
                'attention_scores': torch.empty(
                    (8, 32, 512, 512),  # batch, heads, seq_len, seq_len
                    dtype=torch.bfloat16,
                    device=device
                )
            }
    
    def get_stage_memory(self, device_id: int, tensor_type: str, 
                        shape: Tuple[int, ...]):
        """获取阶段内存"""
        pool = self.stage_memory_pools[device_id][tensor_type]
        
        # 返回适当大小的切片
        if len(shape) == 3:  # hidden_states
            return pool[:shape[0], :shape[1], :shape[2]]
        elif len(shape) == 4:  # attention_scores
            return pool[:shape[0], :shape[1], :shape[2], :shape[3]]
        else:
            return pool
    
    def optimize_pipeline_memory(self, model: nn.Module):
        """优化流水线内存"""
        # 1. 优化内存布局
        self.memory_manager.optimize_memory_layout(model)
        
        # 2. 预分配流水线内存
        self._preallocate_pipeline_memory()
        
        # 3. 设置内存池
        self._setup_memory_pools()
    
    def _preallocate_pipeline_memory(self):
        """预分配流水线内存"""
        # 为每个阶段预分配内存，减少动态分配
        pass
    
    def _setup_memory_pools(self):
        """设置内存池"""
        # 设置不同大小的内存池
        pass
    
    def get_optimization_stats(self) -> Dict[str, any]:
        """获取优化统计"""
        return {
            'communication': self.comm_optimizer.comm_stats,
            'memory': self.memory_manager.get_memory_usage(),
        }

# 使用示例
def demonstrate_optimization():
    """演示优化效果"""
    device_map = {
        "model.embed_tokens": 0,
        "model.layers.0": 0, "model.layers.1": 0,
        "model.layers.16": 1, "model.layers.17": 1,
        "model.norm": 1, "lm_head": 1
    }
    
    # 创建优化器
    optimizer = PipelineMemoryOptimizer(device_map)
    
    # 演示异步传输
    tensor = torch.randn(8, 512, 4096, dtype=torch.bfloat16, device="cuda:0")
    
    with optimizer.comm_optimizer.async_transfer(tensor, torch.device("cuda:1")) as transferred:
        print(f"传输完成: {transferred.shape} on {transferred.device}")
    
    # 获取统计信息
    stats = optimizer.get_optimization_stats()
    print(f"通信带宽: {stats['communication']['avg_bandwidth']:.2f} GB/s")
    print(f"内存使用: {stats['memory']}")

if __name__ == "__main__":
    demonstrate_optimization()
