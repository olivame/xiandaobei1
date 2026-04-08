# async_inference_engine.py
# 异步推理引擎 - 支持流水线并行和批处理优化

import asyncio
import torch
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading
from queue import Queue, Empty, PriorityQueue

@dataclass
class InferenceRequest:
    """推理请求"""
    request_id: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    max_new_tokens: int = 50
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.95
    do_sample: bool = True
    priority: int = 0  # 优先级，数字越小优先级越高
    timestamp: float = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()

@dataclass
class InferenceResponse:
    """推理响应"""
    request_id: str
    generated_ids: torch.Tensor
    generated_text: str
    latency: float
    tokens_per_second: float
    success: bool
    error_message: Optional[str] = None

class AsyncInferenceEngine:
    """异步推理引擎"""
    
    def __init__(self, model, tokenizer, device_map: Dict[str, int], 
                 max_batch_size: int = 8, pipeline_depth: int = 4):
        self.model = model
        self.tokenizer = tokenizer
        self.device_map = device_map
        self.max_batch_size = max_batch_size
        self.pipeline_depth = pipeline_depth
        
        # 请求队列（优先级队列）
        self.request_queue = PriorityQueue()
        self.response_queue = Queue()
        
        # 批处理管理
        self.pending_requests: List[InferenceRequest] = []
        self.batch_processor = None
        
        # 性能统计
        self.stats = {
            'total_requests': 0,
            'completed_requests': 0,
            'avg_latency': 0.0,
            'avg_tokens_per_second': 0.0,
            'queue_wait_time': 0.0
        }
        
        # 启动处理线程
        self._start_processing()
    
    def _start_processing(self):
        """启动异步处理"""
        # 批处理线程
        self.batch_thread = threading.Thread(target=self._batch_processor_worker, daemon=True)
        self.batch_thread.start()
        
        # 响应处理线程
        self.response_thread = threading.Thread(target=self._response_processor_worker, daemon=True)
        self.response_thread.start()
    
    async def generate_async(self, 
                           prompt: str, 
                           max_new_tokens: int = 50,
                           temperature: float = 1.0,
                           top_k: int = 50,
                           top_p: float = 0.95,
                           do_sample: bool = True,
                           priority: int = 0) -> InferenceResponse:
        """异步生成文本"""
        
        # 编码输入
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        position_ids = torch.arange(input_ids.size(1)).unsqueeze(0)
        
        # 创建请求
        request = InferenceRequest(
            request_id=f"req_{int(time.time() * 1000)}",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            priority=priority
        )
        
        # 添加到队列
        self.request_queue.put((request.priority, request.timestamp, request))
        self.stats['total_requests'] += 1
        
        # 等待响应
        while True:
            try:
                response = self.response_queue.get_nowait()
                if response.request_id == request.request_id:
                    return response
                else:
                    # 重新放回队列
                    self.response_queue.put(response)
            except Empty:
                await asyncio.sleep(0.001)  # 1ms轮询
    
    def _batch_processor_worker(self):
        """批处理工作线程"""
        while True:
            try:
                # 收集批次
                batch = self._collect_batch()
                if batch:
                    # 处理批次
                    self._process_batch(batch)
                    
            except Exception as e:
                print(f"Batch processor error: {e}")
                time.sleep(0.1)
    
    def _collect_batch(self) -> Optional[List[InferenceRequest]]:
        """收集批次请求"""
        batch = []
        timeout = 0.01  # 10ms超时
        
        # 尝试收集批次
        start_time = time.time()
        while len(batch) < self.max_batch_size and (time.time() - start_time) < timeout:
            try:
                _, _, request = self.request_queue.get(timeout=0.001)
                batch.append(request)
            except Empty:
                break
        
        # 如果批次太小，等待更多请求
        if len(batch) < self.max_batch_size // 2 and len(batch) > 0:
            time.sleep(0.005)  # 等待5ms
            while len(batch) < self.max_batch_size:
                try:
                    _, _, request = self.request_queue.get(timeout=0.001)
                    batch.append(request)
                except Empty:
                    break
        
        return batch if batch else None
    
    def _process_batch(self, batch: List[InferenceRequest]):
        """处理批次"""
        try:
            # 对齐批次大小
            max_seq_len = max(req.input_ids.size(1) for req in batch)
            
            # 填充批次
            padded_input_ids = []
            padded_attention_mask = []
            padded_position_ids = []
            
            for req in batch:
                pad_len = max_seq_len - req.input_ids.size(1)
                if pad_len > 0:
                    pad_tokens = torch.full((req.input_ids.size(0), pad_len), 
                                          self.tokenizer.pad_token_id, 
                                          dtype=req.input_ids.dtype)
                    input_ids = torch.cat([pad_tokens, req.input_ids], dim=1)
                    
                    pad_mask = torch.zeros((req.attention_mask.size(0), pad_len), 
                                         dtype=req.attention_mask.dtype)
                    attention_mask = torch.cat([pad_mask, req.attention_mask], dim=1)
                else:
                    input_ids = req.input_ids
                    attention_mask = req.attention_mask
                
                position_ids = torch.arange(max_seq_len).unsqueeze(0)
                
                padded_input_ids.append(input_ids)
                padded_attention_mask.append(attention_mask)
                padded_position_ids.append(position_ids)
            
            # 合并批次
            batch_input_ids = torch.cat(padded_input_ids, dim=0)
            batch_attention_mask = torch.cat(padded_attention_mask, dim=0)
            batch_position_ids = torch.cat(padded_position_ids, dim=0)
            
            # 执行推理
            start_time = time.time()
            
            # 使用流水线并行
            generated_ids = self._generate_with_pipeline(
                batch_input_ids, batch_attention_mask, batch_position_ids, batch
            )
            
            total_time = time.time() - start_time
            
            # 处理响应
            self._process_responses(batch, generated_ids, total_time)
            
        except Exception as e:
            # 错误处理
            for req in batch:
                response = InferenceResponse(
                    request_id=req.request_id,
                    generated_ids=torch.empty(0),
                    generated_text="",
                    latency=0.0,
                    tokens_per_second=0.0,
                    success=False,
                    error_message=str(e)
                )
                self.response_queue.put(response)
    
    def _generate_with_pipeline(self, 
                               input_ids: torch.Tensor,
                               attention_mask: torch.Tensor, 
                               position_ids: torch.Tensor,
                               requests: List[InferenceRequest]) -> torch.Tensor:
        """使用流水线并行生成"""
        
        # 移动到第一个设备
        device = list(self.device_map.values())[0]
        input_ids = input_ids.to(f"cuda:{device}")
        attention_mask = attention_mask.to(f"cuda:{device}")
        position_ids = position_ids.to(f"cuda:{device}")
        
        # 获取最大生成长度
        max_new_tokens = max(req.max_new_tokens for req in requests)
        
        # 生成参数
        generation_config = {
            'max_new_tokens': max_new_tokens,
            'temperature': requests[0].temperature,  # 简化：使用第一个请求的参数
            'top_k': requests[0].top_k,
            'top_p': requests[0].top_p,
            'do_sample': requests[0].do_sample,
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
            'use_cache': True,
        }
        
        # 执行生成
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **generation_config
            )
        
        return generated_ids
    
    def _process_responses(self, 
                          batch: List[InferenceRequest], 
                          generated_ids: torch.Tensor, 
                          total_time: float):
        """处理响应"""
        
        batch_size = generated_ids.size(0)
        
        for i, req in enumerate(batch):
            if i >= batch_size:
                break
                
            # 提取生成的token
            input_len = req.input_ids.size(1)
            response_ids = generated_ids[i, input_len:]
            
            # 解码
            generated_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            
            # 计算性能指标
            num_tokens = response_ids.size(0)
            latency = total_time / batch_size  # 平均延迟
            tokens_per_second = num_tokens / latency if latency > 0 else 0
            
            # 创建响应
            response = InferenceResponse(
                request_id=req.request_id,
                generated_ids=response_ids,
                generated_text=generated_text,
                latency=latency,
                tokens_per_second=tokens_per_second,
                success=True
            )
            
            self.response_queue.put(response)
            self.stats['completed_requests'] += 1
    
    def _response_processor_worker(self):
        """响应处理工作线程"""
        while True:
            try:
                # 更新统计信息
                self._update_stats()
                time.sleep(0.1)
            except Exception as e:
                print(f"Response processor error: {e}")
                time.sleep(0.1)
    
    def _update_stats(self):
        """更新统计信息"""
        if self.stats['completed_requests'] > 0:
            # 这里可以添加更复杂的统计逻辑
            pass
    
    def get_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        return self.stats.copy()
    
    def shutdown(self):
        """关闭引擎"""
        # 清理资源
        pass

# 使用示例
async def example_usage():
    """使用示例"""
    # 假设已有model和tokenizer
    model = None  # 您的模型
    tokenizer = None  # 您的分词器
    device_map = {"model.embed_tokens": 0, "model.layers.0": 0, 
                  "model.layers.16": 1, "model.norm": 1, "lm_head": 1}
    
    # 创建异步推理引擎
    engine = AsyncInferenceEngine(model, tokenizer, device_map)
    
    # 并发发送多个请求
    tasks = []
    for i in range(10):
        task = engine.generate_async(
            prompt=f"Hello, this is request {i}. Please continue:",
            max_new_tokens=50,
            priority=i % 2  # 交替优先级
        )
        tasks.append(task)
    
    # 等待所有请求完成
    responses = await asyncio.gather(*tasks)
    
    # 处理响应
    for response in responses:
        if response.success:
            print(f"Generated: {response.generated_text}")
            print(f"Latency: {response.latency:.3f}s, TPS: {response.tokens_per_second:.1f}")
        else:
            print(f"Error: {response.error_message}")
    
    # 获取统计信息
    stats = engine.get_stats()
    print(f"Stats: {stats}")
