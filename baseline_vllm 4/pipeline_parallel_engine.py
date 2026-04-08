# pipeline_parallel_engine.py
# 双卡流水线并行推理引擎

import asyncio
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ThreadPoolExecutor
import time
from queue import Queue, Empty
import threading

class PipelineStage:
    """流水线阶段基类"""
    def __init__(self, stage_id: int, device: torch.device):
        self.stage_id = stage_id
        self.device = device
        self.model_part = None
        
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """前向传播"""
        raise NotImplementedError

class MixtralPipelineStage(PipelineStage):
    """Mixtral模型流水线阶段"""
    def __init__(self, stage_id: int, device: torch.device, layers: List[nn.Module]):
        super().__init__(stage_id, device)
        self.layers = nn.ModuleList(layers)
        self.layers.to(device)
        
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """执行当前阶段的所有层"""
        for layer in self.layers:
            hidden_states = layer(hidden_states, **kwargs)[0]
        return hidden_states

class PipelineBatch:
    """流水线批次"""
    def __init__(self, batch_id: int, input_ids: torch.Tensor, 
                 attention_mask: torch.Tensor, position_ids: torch.Tensor):
        self.batch_id = batch_id
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.position_ids = position_ids
        self.hidden_states = None
        self.stage_timestamps = {}
        self.completed = False
        
    def start_stage(self, stage_id: int):
        self.stage_timestamps[stage_id] = time.time()
        
    def end_stage(self, stage_id: int):
        if stage_id in self.stage_timestamps:
            duration = time.time() - self.stage_timestamps[stage_id]
            print(f"Batch {self.batch_id} Stage {stage_id}: {duration:.3f}s")

class PipelineParallelEngine:
    """流水线并行推理引擎"""
    
    def __init__(self, model: nn.Module, device_map: Dict[str, int], 
                 num_micro_batches: int = 4, overlap_communication: bool = True):
        self.model = model
        self.device_map = device_map
        self.num_micro_batches = num_micro_batches
        self.overlap_communication = overlap_communication
        
        # 设备信息
        self.devices = [torch.device(f"cuda:{i}") for i in range(len(device_map))]
        self.num_stages = len(self.devices)
        
        # 流水线阶段
        self.stages: List[PipelineStage] = []
        self._setup_pipeline_stages()
        
        # 通信流
        self.communication_streams = [torch.cuda.Stream(device) for device in self.devices]
        
        # 批次管理
        self.batch_queue = Queue()
        self.result_queue = Queue()
        self.next_batch_id = 0
        
        # 性能统计
        self.stage_times = {i: [] for i in range(self.num_stages)}
        
    def _setup_pipeline_stages(self):
        """设置流水线阶段"""
        # 获取层分布
        layer_distribution = self._get_layer_distribution()
        
        for stage_id, (device, layers) in enumerate(layer_distribution):
            if stage_id == 0:
                # 第一阶段：embedding
                stage = EmbeddingStage(stage_id, device, self.model.model.embed_tokens)
            elif stage_id == self.num_stages - 1:
                # 最后阶段：norm + lm_head
                stage = OutputStage(stage_id, device, self.model.norm, self.model.lm_head)
            else:
                # 中间阶段：transformer层
                stage = MixtralPipelineStage(stage_id, device, layers)
            
            self.stages.append(stage)
    
    def _get_layer_distribution(self) -> List[Tuple[torch.device, List[nn.Module]]]:
        """根据device_map获取层分布"""
        layer_dist = []
        
        # 第一阶段：embedding
        embed_device = self.devices[0]
        layer_dist.append((embed_device, []))
        
        # 中间阶段：transformer层
        layers = self.model.model.layers
        layers_per_stage = len(layers) // (self.num_stages - 2)  # 减去embedding和output阶段
        
        for stage_id in range(1, self.num_stages - 1):
            device = self.devices[stage_id % len(self.devices)]
            start_idx = (stage_id - 1) * layers_per_stage
            end_idx = start_idx + layers_per_stage
            
            if stage_id == self.num_stages - 2:  # 最后一个中间阶段
                end_idx = len(layers)
                
            stage_layers = layers[start_idx:end_idx]
            layer_dist.append((device, stage_layers))
        
        # 最后阶段：norm + lm_head
        output_device = self.devices[-1]
        layer_dist.append((output_device, []))
        
        return layer_dist
    
    async def process_batch_async(self, input_ids: torch.Tensor, 
                                 attention_mask: torch.Tensor,
                                 position_ids: torch.Tensor) -> torch.Tensor:
        """异步处理单个批次"""
        batch = PipelineBatch(self.next_batch_id, input_ids, attention_mask, position_ids)
        self.next_batch_id += 1
        
        # 将批次放入队列
        self.batch_queue.put(batch)
        
        # 等待结果
        while not batch.completed:
            await asyncio.sleep(0.001)  # 1ms轮询
            
        return batch.hidden_states
    
    def start_pipeline_processing(self):
        """启动流水线处理"""
        def pipeline_worker():
            while True:
                try:
                    # 获取批次
                    batch = self.batch_queue.get(timeout=1.0)
                    
                    # 执行流水线
                    self._execute_pipeline(batch)
                    
                    # 标记完成
                    batch.completed = True
                    self.result_queue.put(batch)
                    
                except Empty:
                    continue
                except Exception as e:
                    print(f"Pipeline error: {e}")
                    continue
        
        # 启动工作线程
        self.pipeline_thread = threading.Thread(target=pipeline_worker, daemon=True)
        self.pipeline_thread.start()
    
    def _execute_pipeline(self, batch: PipelineBatch):
        """执行流水线处理"""
        hidden_states = batch.input_ids
        
        # 微批次分割
        micro_batches = self._split_micro_batches(batch)
        
        # 流水线执行
        for micro_batch in micro_batches:
            self._process_micro_batch(micro_batch)
    
    def _split_micro_batches(self, batch: PipelineBatch) -> List[PipelineBatch]:
        """分割微批次"""
        batch_size = batch.input_ids.size(0)
        micro_batch_size = max(1, batch_size // self.num_micro_batches)
        
        micro_batches = []
        for i in range(0, batch_size, micro_batch_size):
            end_idx = min(i + micro_batch_size, batch_size)
            
            micro_batch = PipelineBatch(
                batch_id=f"{batch.batch_id}_{i//micro_batch_size}",
                input_ids=batch.input_ids[i:end_idx],
                attention_mask=batch.attention_mask[i:end_idx] if batch.attention_mask is not None else None,
                position_ids=batch.position_ids[i:end_idx] if batch.position_ids is not None else None
            )
            micro_batches.append(micro_batch)
        
        return micro_batches
    
    def _process_micro_batch(self, micro_batch: PipelineBatch):
        """处理微批次"""
        hidden_states = micro_batch.input_ids.to(self.stages[0].device)
        
        # 流水线执行
        for stage_id, stage in enumerate(self.stages):
            micro_batch.start_stage(stage_id)
            
            # 前向传播
            with torch.cuda.stream(self.communication_streams[stage.device.index]):
                hidden_states = stage.forward(hidden_states, 
                                            attention_mask=micro_batch.attention_mask,
                                            position_ids=micro_batch.position_ids)
            
            # 异步通信（如果需要）
            if stage_id < len(self.stages) - 1:
                next_device = self.stages[stage_id + 1].device
                if hidden_states.device != next_device:
                    hidden_states = hidden_states.to(next_device, non_blocking=True)
            
            micro_batch.end_stage(stage_id)
        
        # 保存结果
        micro_batch.hidden_states = hidden_states

class EmbeddingStage(PipelineStage):
    """嵌入阶段"""
    def __init__(self, stage_id: int, device: torch.device, embed_layer: nn.Module):
        super().__init__(stage_id, device)
        self.embed_layer = embed_layer.to(device)
        
    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.embed_layer(input_ids)

class OutputStage(PipelineStage):
    """输出阶段"""
    def __init__(self, stage_id: int, device: torch.device, norm_layer: nn.Module, lm_head: nn.Module):
        super().__init__(stage_id, device)
        self.norm_layer = norm_layer.to(device)
        self.lm_head = lm_head.to(device)
        
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        hidden_states = self.norm_layer(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits

# 使用示例
def create_pipeline_engine(model, device_map):
    """创建流水线并行引擎"""
    engine = PipelineParallelEngine(
        model=model,
        device_map=device_map,
        num_micro_batches=4,  # 微批次数量
        overlap_communication=True
    )
    engine.start_pipeline_processing()
    return engine
