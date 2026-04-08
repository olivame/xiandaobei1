# pipeline_integration.py
# 将流水线并行集成到现有的baseline代码中

import torch
import asyncio
from typing import Dict, List, Any
from baseline import load_model_and_tokenizer, generate_minpad
from pipeline_parallel_engine import PipelineParallelEngine
from async_inference_engine import AsyncInferenceEngine

class PipelineOptimizedBaseline:
    """流水线优化的基线版本"""
    
    def __init__(self, model_dir: str, enable_pipeline: bool = True, 
                 enable_async: bool = True, pipeline_depth: int = 4):
        self.model_dir = model_dir
        self.enable_pipeline = enable_pipeline
        self.enable_async = enable_async
        self.pipeline_depth = pipeline_depth
        
        # 加载模型
        self.tokenizer, self.model = self._load_model_with_pipeline_optimization()
        
        # 初始化推理引擎
        if enable_async:
            self.async_engine = self._create_async_engine()
        else:
            self.async_engine = None
    
    def _load_model_with_pipeline_optimization(self):
        """加载模型并进行流水线优化"""
        # 使用您现有的加载函数
        tokenizer, model = load_model_and_tokenizer(self.model_dir, "auto")
        
        if self.enable_pipeline:
            # 应用流水线并行优化
            model = self._apply_pipeline_optimizations(model)
        
        return tokenizer, model
    
    def _apply_pipeline_optimizations(self, model):
        """应用流水线并行优化"""
        # 1. 优化设备分布
        device_map = self._optimize_device_map(model)
        
        # 2. 启用流水线友好的编译
        if hasattr(torch, 'compile'):
            model = torch.compile(
                model,
                backend="inductor",
                mode="max-autotune",
                dynamic=True,
                fullgraph=False,  # 流水线并行可能需要部分图
                options={
                    "triton.cudagraphs": True,
                    "triton.autotune": True,
                }
            )
        
        # 3. 设置CUDA流优化
        self._setup_cuda_streams()
        
        return model
    
    def _optimize_device_map(self, model):
        """优化设备映射以支持流水线并行"""
        # 获取当前设备映射
        current_device_map = getattr(model, "hf_device_map", {})
        
        # 分析层分布
        layers_per_gpu = self._analyze_layer_distribution(model)
        
        # 重新分配以优化流水线
        optimized_map = {}
        
        # Embedding层 - GPU 0
        optimized_map["model.embed_tokens"] = 0
        
        # Transformer层 - 均匀分布
        layers = model.model.layers
        layers_per_stage = len(layers) // 2  # 双卡
        
        for i, layer in enumerate(layers):
            layer_name = f"model.layers.{i}"
            if i < layers_per_stage:
                optimized_map[layer_name] = 0
            else:
                optimized_map[layer_name] = 1
        
        # 输出层 - GPU 1
        optimized_map["model.norm"] = 1
        optimized_map["lm_head"] = 1
        
        return optimized_map
    
    def _analyze_layer_distribution(self, model):
        """分析层分布"""
        layers = model.model.layers
        total_params = sum(p.numel() for p in layers.parameters())
        
        # 计算每层的参数量
        layer_params = []
        for i, layer in enumerate(layers):
            params = sum(p.numel() for p in layer.parameters())
            layer_params.append(params)
        
        return layer_params
    
    def _setup_cuda_streams(self):
        """设置CUDA流优化"""
        # 为每个GPU创建多个流
        self.cuda_streams = {}
        for device_id in [0, 1]:
            device = torch.device(f"cuda:{device_id}")
            self.cuda_streams[device_id] = [
                torch.cuda.Stream(device) for _ in range(4)  # 每个GPU 4个流
            ]
    
    def _create_async_engine(self):
        """创建异步推理引擎"""
        device_map = self._optimize_device_map(self.model)
        
        return AsyncInferenceEngine(
            model=self.model,
            tokenizer=self.tokenizer,
            device_map=device_map,
            max_batch_size=8,
            pipeline_depth=self.pipeline_depth
        )
    
    async def generate_async(self, prompts: List[str], **generation_kwargs) -> List[str]:
        """异步生成"""
        if not self.enable_async or self.async_engine is None:
            # 回退到同步生成
            return self.generate_sync(prompts, **generation_kwargs)
        
        # 并发处理所有提示
        tasks = []
        for prompt in prompts:
            task = self.async_engine.generate_async(prompt, **generation_kwargs)
            tasks.append(task)
        
        # 等待所有任务完成
        responses = await asyncio.gather(*tasks)
        
        # 提取生成的文本
        results = []
        for response in responses:
            if response.success:
                results.append(response.generated_text)
            else:
                results.append(f"Error: {response.error_message}")
        
        return results
    
    def generate_sync(self, prompts: List[str], **generation_kwargs) -> List[str]:
        """同步生成（保持原有接口兼容性）"""
        return generate_minpad(
            self.model, 
            self.tokenizer, 
            prompts,
            **generation_kwargs
        )
    
    def benchmark_pipeline_performance(self, test_prompts: List[str], 
                                     num_iterations: int = 10) -> Dict[str, float]:
        """基准测试流水线性能"""
        import time
        
        # 同步生成基准
        sync_times = []
        for _ in range(num_iterations):
            start = time.time()
            self.generate_sync(test_prompts)
            sync_times.append(time.time() - start)
        
        # 异步生成基准
        async def async_benchmark():
            async_times = []
            for _ in range(num_iterations):
                start = time.time()
                await self.generate_async(test_prompts)
                async_times.append(time.time() - start)
            return async_times
        
        async_times = asyncio.run(async_benchmark())
        
        # 计算统计信息
        sync_avg = sum(sync_times) / len(sync_times)
        async_avg = sum(async_times) / len(async_times)
        
        return {
            'sync_avg_latency': sync_avg,
            'async_avg_latency': async_avg,
            'speedup_ratio': sync_avg / async_avg,
            'sync_min_latency': min(sync_times),
            'sync_max_latency': max(sync_times),
            'async_min_latency': min(async_times),
            'async_max_latency': max(async_times),
        }
    
    def get_memory_usage(self) -> Dict[str, float]:
        """获取内存使用情况"""
        memory_usage = {}
        
        for device_id in [0, 1]:
            if torch.cuda.is_available():
                device = torch.device(f"cuda:{device_id}")
                allocated = torch.cuda.memory_allocated(device) / 1024**3  # GB
                reserved = torch.cuda.memory_reserved(device) / 1024**3    # GB
                
                memory_usage[f'gpu_{device_id}_allocated'] = allocated
                memory_usage[f'gpu_{device_id}_reserved'] = reserved
        
        return memory_usage

# 使用示例和集成指导
def integrate_pipeline_parallel():
    """集成流水线并行到现有代码的指导"""
    
    print("🚀 流水线并行集成步骤：")
    print()
    print("1. 替换现有的模型加载代码：")
    print("""
    # 原来：
    tokenizer, model = load_model_and_tokenizer(MODEL_DIR, DEVICE_MAP)
    
    # 改为：
    pipeline_baseline = PipelineOptimizedBaseline(
        model_dir=MODEL_DIR,
        enable_pipeline=True,
        enable_async=True,
        pipeline_depth=4
    )
    """)
    
    print("2. 使用异步生成接口：")
    print("""
    # 异步生成（推荐）
    async def main():
        prompts = ["Hello, how are you?", "What is AI?"]
        results = await pipeline_baseline.generate_async(prompts)
        return results
    
    # 同步生成（保持兼容）
    results = pipeline_baseline.generate_sync(prompts)
    """)
    
    print("3. 性能监控：")
    print("""
    # 基准测试
    benchmark_results = pipeline_baseline.benchmark_pipeline_performance(test_prompts)
    print(f"加速比: {benchmark_results['speedup_ratio']:.2f}x")
    
    # 内存监控
    memory_usage = pipeline_baseline.get_memory_usage()
    print(f"GPU内存使用: {memory_usage}")
    """)

if __name__ == "__main__":
    integrate_pipeline_parallel()
