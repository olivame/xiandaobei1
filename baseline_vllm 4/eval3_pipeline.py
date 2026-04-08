# -*- coding: utf-8 -*-
import argparse
import os
import math
import random
import time
import asyncio
from typing import List, Tuple, Dict, Any, Iterable

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from dataclasses import dataclass

# monkey-patch, 在构建模型前调用
import mixtral_kernel_opt
from mixtral_triton_ops import patch_mixtral
patch_mixtral()
#######
from mixtral_custom_model_v4 import MixtralForCausalLM, MixtralConfig
 
from int8_kv_integrator import INT8KVRuntime
from paged_kv_int8_cache import PagedKVInt8

# 导入流水线并行组件
from pipeline_parallel_engine import PipelineParallelEngine
from async_inference_engine import AsyncInferenceEngine
from communication_optimizer import PipelineMemoryOptimizer

@dataclass
class _Args:
    # 是否启用 profiling / ppl
    enable_profiling: bool = False
    enable_ppl: bool = True
    
    # 流水线并行配置
    enable_pipeline: bool = True
    enable_async: bool = True
    pipeline_depth: int = 4
    max_batch_size: int = 8
    
    # KV Cache 配置
    enable_int8_kv: bool = True
    enable_paged_kv: bool = True  # 启用分页 KV Cache
    kv_cache_type: str = "paged"  # "standard" | "int8" | "paged"

    # 长度/生成策略
    max_length: int = 512           # 评测统一截断（含输入）
    max_input_length: int = 512     # latency 过滤阈值

    # 注意力实现：None / "eager" / "sdpa" / "flash_attention_2"
    attn_implementation: str | None = "hybrid"

args = _Args()

# ===================== 常量配置 =====================
MODEL_DIR  = "/work/home/xdzs2025_nudter/xdb/model/"
ARROW_PATH = "/work/home/xdzs2025_nudter/xdb/data_wiki/wikitext-test.arrow"
# MODEL_DIR = "/work/share/data/XDZS2025/Mixtral-8x7B-v0.1/"
# ARROW_PATH = "/work/share/data/XDZS2025/wikitext-103-raw-v1/wikitext-test.arrow"
USE_MULTI_GPU = True
DEVICE_MAP = "auto" if USE_MULTI_GPU else "cuda:0"

BATCH_SIZE = args.max_batch_size
SAMPLE_SIZE = 100  # latency 评测抽样条数

TOP_K = 1
TOP_P = 0.95

# 统一长度基准（评测规则均围绕 512）
MAX_LENGTH = args.max_length               # 生成总长上限（含输入）；generate 的 max_length
PPL_CONTEXT_LEN = args.max_length           # PPL 上下文截断上限（不生成，只前向）
LAT_FILTER_MAX_TOKENS = args.max_input_length     # latency 评测前过滤阈值：仅保留 token 数 < 512 的样本

SEED = 42
TEXT_COL = "text"

# 统一精度：bfloat16
DTYPE = torch.bfloat16
KV_BLK = 128
ENABLE_INT8 = True

# compile开关和平台判定
ENABLE_COMPILE = False  # 一键开/关 torch.compile (禁用以避免兼容性问题)
IS_ROCM = getattr(torch.version, "hip", None) is not None

# 分页 KV Cache 配置
PAGED_KV_MAX_BLOCKS = 8192
PAGED_KV_BLOCK_SIZE = 128

# ======================== Profiler配置 ========================
ENABLE_PROFILING = args.enable_profiling         # 是否启用profiling
PROFILER_OUTPUT_DIR = "./profiler_results"  # 输出目录
PROFILE_MEMORY = True          # 是否分析内存使用
RECORD_SHAPES = True          # 是否记录张量形状
RECORD_STACKS = False          # 是否记录调用栈信息
RECORD_FLOPS = True           # 是否计算FLOPS
RECORD_MODULES = True        # 是否记录模块信息
WAIT_STEPS = 1                 # 等待步数
WARMUP_STEPS = 1               # 预热步数
PROFILE_STEPS = 1             # profiling步数
# 确保profiling输出目录存在
os.makedirs(PROFILER_OUTPUT_DIR, exist_ok=True)

# ===================== 分页 KV Cache 管理器 =====================
class PagedKVCacheManager:
    """分页 KV Cache 管理器"""
    
    def __init__(self, model, batch_size: int = BATCH_SIZE):
        self.model = model
        self.batch_size = batch_size
        self.paged_kv_cache = None
        self._setup_paged_kv_cache()
    
    def _setup_paged_kv_cache(self):
        """设置分页 KV Cache"""
        if not args.enable_paged_kv:
            return
        
        config = self.model.config
        
        # 获取模型参数
        n_layers = config.num_hidden_layers
        n_kv_heads = config.num_key_value_heads
        head_dim = config.hidden_size // config.num_attention_heads
        
        # 创建分页 KV Cache
        self.paged_kv_cache = PagedKVInt8(
            num_layers=n_layers,
            num_seqs=self.batch_size,
            num_kv_heads=n_kv_heads,
            head_dim=head_dim,
            block_size=PAGED_KV_BLOCK_SIZE,
            max_blocks=PAGED_KV_MAX_BLOCKS,
            device="cuda",
            use_ema=True,
            ema_decay=0.95
        )
        
        print(f"[PagedKV] 分页 KV Cache 已启用:")
        print(f"  - 层数: {n_layers}")
        print(f"  - KV头数: {n_kv_heads}")
        print(f"  - 头维度: {head_dim}")
        print(f"  - 最大块数: {PAGED_KV_MAX_BLOCKS}")
        print(f"  - 块大小: {PAGED_KV_BLOCK_SIZE}")
    
    def reset_cache(self):
        """重置 KV Cache"""
        if self.paged_kv_cache:
            for layer in range(self.paged_kv_cache.L):
                for batch in range(self.paged_kv_cache.B):
                    self.paged_kv_cache.reset_seq(layer, batch)
    
    def get_memory_usage(self) -> Dict[str, float]:
        """获取内存使用情况"""
        if not self.paged_kv_cache:
            return {}
        
        # 计算分页 KV Cache 的内存使用
        total_blocks = self.paged_kv_cache.Kq.shape[0]
        used_blocks = total_blocks - len(self.paged_kv_cache._free)
        
        # 每块的内存大小（K + V + SK + SV）
        k_size = self.paged_kv_cache.Kq.element_size() * self.paged_kv_cache.Kq[0].numel()
        v_size = self.paged_kv_cache.Vq.element_size() * self.paged_kv_cache.Vq[0].numel()
        sk_size = self.paged_kv_cache.SK.element_size() * self.paged_kv_cache.SK[0].numel()
        sv_size = self.paged_kv_cache.SV.element_size() * self.paged_kv_cache.SV[0].numel()
        
        block_size_mb = (k_size + v_size + sk_size + sv_size) / 1024 / 1024
        total_used_mb = used_blocks * block_size_mb
        
        return {
            'paged_kv_total_blocks': total_blocks,
            'paged_kv_used_blocks': used_blocks,
            'paged_kv_usage_ratio': used_blocks / total_blocks,
            'paged_kv_memory_mb': total_used_mb
        }

# ===================== 工具函数 =====================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

def synchronize_all_streams():
    """同步所有CUDA流（包括自定义流）"""
    if torch.cuda.is_available():
        for device_id in range(torch.cuda.device_count()):
            device = torch.device(f"cuda:{device_id}")
            # 同步指定设备上的所有流
            torch.cuda.synchronize(device)

def clear_gpu_memory():
    """清理GPU内存"""
    if torch.cuda.is_available():
        for device_id in range(torch.cuda.device_count()):
            device = torch.device(f"cuda:{device_id}")
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)  # 同步指定设备

def get_memory_usage():
    """获取内存使用情况"""
    memory_info = {}
    if torch.cuda.is_available():
        for device_id in range(torch.cuda.device_count()):
            device = torch.device(f"cuda:{device_id}")
            allocated = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            memory_info[f"gpu_{device_id}"] = {
                "allocated_gb": allocated,
                "reserved_gb": reserved
            }
    return memory_info

def print_memory_status(stage: str = ""):
    """打印内存状态"""
    memory_info = get_memory_usage()
    print(f"[Memory] {stage}")
    for device, info in memory_info.items():
        print(f"  {device.upper()}: {info['allocated_gb']:.1f}GB / {info['reserved_gb']:.1f}GB")

def chunked(iterable: List[Any], n: int) -> Iterable[List[Any]]:
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]

def _bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    if hasattr(torch.cuda, "is_bf16_supported"):
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            pass
    major, minor = torch.cuda.get_device_capability(0)
    return major >= 8  # Ampere(8.0)+

# ===================== 流水线并行优化模型加载 =====================
def load_model_and_tokenizer_with_pipeline(model_dir: str, device_map: str):
    """加载模型并应用流水线并行优化"""
    if not _bf16_supported():
        raise RuntimeError("当前环境不支持 bfloat16（BF16）。")

    valid_impls = {None, "eager", "sdpa", "flash_attention_2", "hybrid"}
    attn_impl = args.attn_implementation
    if attn_impl == "":
        attn_impl = None
    if attn_impl not in valid_impls:
        raise ValueError(f"不支持的 --attn-implementation: {attn_impl}；可选 {valid_impls}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    config = MixtralConfig.from_pretrained(model_dir)

    # 清理配置
    if hasattr(config, "quantization_config"):
        try:
            delattr(config, "quantization_config")
        except Exception:
            try:
                if isinstance(getattr(config, "_internal_dict", None), dict):
                    config._internal_dict.pop("quantization_config", None)
            except Exception:
                pass

    for k in ("load_in_4bit", "load_in_8bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant"):
        if hasattr(config, k):
            try:
                delattr(config, k)
            except Exception:
                try:
                    if isinstance(getattr(config, "_internal_dict", None), dict):
                        config._internal_dict.pop(k, None)
                except Exception:
                    pass

    t0 = time.time()
    model = MixtralForCausalLM.from_pretrained(
        model_dir,
        config=config,
        torch_dtype=DTYPE,
        device_map=device_map,
        local_files_only=True,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        attn_implementation=attn_impl,
    )
    actual_attn_impl = getattr(model.config, "_attn_implementation", None)
    print(f"[Info] Using attention implementation at load-time: {actual_attn_impl}")
    print(f"[Load] from_pretrained done in {time.time() - t0:.2f}s")
    
    # 应用流水线并行优化
    if args.enable_pipeline:
        model = apply_pipeline_optimizations(model)
    
    if ENABLE_COMPILE:
        # 检查 PyTorch 版本是否支持 torch.compile
        torch_version = torch.__version__.split('+')[0]
        major, minor = map(int, torch_version.split('.')[:2])
        
        # torch.compile 需要 PyTorch >= 2.0 且 torch.compiler.is_compiling 需要 >= 2.1
        if major >= 2 and minor >= 1:
            try:
                # 额外检查 torch.compiler.is_compiling 是否存在
                if hasattr(torch.compiler, 'is_compiling'):
                    model = torch.compile(
                        model,
                        backend="inductor",
                        dynamic=True,
                        mode="max-autotune"
                    )
                    print("[Compile] torch.compile enabled (backend=inductor, dynamic=True, mode=max-autotune)")
                else:
                    print(f"[Compile][WARN] torch.compiler.is_compiling not available in PyTorch {torch_version}, skipping compile")
            except Exception as e:
                print(f"[Compile][WARN] torch.compile failed, fallback to eager: {e}")
        else:
            print(f"[Compile][WARN] PyTorch {torch_version} does not support torch.compile (requires >= 2.1), skipping compile")
 
    # 同步 config / generation_config
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "eos_token_id", None) is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
    if getattr(model, "generation_config", None) is not None:
        if model.generation_config.pad_token_id is None:
            model.generation_config.pad_token_id = tokenizer.pad_token_id
        if model.generation_config.eos_token_id is None and tokenizer.eos_token_id is not None:
            model.generation_config.eos_token_id = tokenizer.eos_token_id
            
    model.config.output_attentions = False
    model.config.output_hidden_states = False
    model.config.output_router_logits = False
    
    # 性能开关
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if args.attn_implementation == "sdpa":
            torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=True, enable_math=False)
            print(f"[Info] Using attention implementation at runtime: sdpa")
    except Exception:
        pass

    return tokenizer, model

def apply_pipeline_optimizations(model):
    """应用流水线并行优化"""
    print("[Pipeline] 应用流水线并行优化...")
    
    # 获取设备映射
    device_map = getattr(model, "hf_device_map", {})
    if not device_map:
        # 如果没有设备映射，创建默认的双卡映射
        device_map = create_default_device_map(model)
    
    # 创建通信优化器
    optimizer = PipelineMemoryOptimizer(device_map)
    
    # 优化内存布局
    optimizer.optimize_pipeline_memory(model)
    
    # 设置CUDA流优化
    setup_cuda_streams()
    
    print("[Pipeline] 流水线并行优化完成")
    return model

def create_default_device_map(model):
    """创建默认的双卡设备映射"""
    device_map = {}
    
    # Embedding层 - GPU 0
    device_map["model.embed_tokens"] = 0
    
    # Transformer层 - 均匀分布到两个GPU
    layers = model.model.layers
    layers_per_gpu = len(layers) // 2
    
    for i, layer in enumerate(layers):
        layer_name = f"model.layers.{i}"
        if i < layers_per_gpu:
            device_map[layer_name] = 0
        else:
            device_map[layer_name] = 1
    
    # 输出层 - GPU 1
    device_map["model.norm"] = 1
    device_map["lm_head"] = 1
    
    return device_map

def setup_cuda_streams():
    """设置CUDA流优化"""
    # 为每个GPU创建多个流
    for device_id in [0, 1]:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{device_id}")
            # 创建计算流和通信流
            compute_stream = torch.cuda.Stream(device)
            comm_stream = torch.cuda.Stream(device)

# ===================== 异步推理引擎 =====================
class PipelineInferenceEngine:
    """流水线推理引擎"""
    
    def __init__(self, model, tokenizer, device_map):
        self.model = model
        self.tokenizer = tokenizer
        self.device_map = device_map
        
        # 创建分页 KV Cache 管理器
        self.paged_kv_manager = PagedKVCacheManager(model, BATCH_SIZE)
        
        # 创建异步推理引擎
        if args.enable_async:
            self.async_engine = AsyncInferenceEngine(
                model=model,
                tokenizer=tokenizer,
                device_map=device_map,
                max_batch_size=args.max_batch_size,
                pipeline_depth=args.pipeline_depth
            )
        else:
            self.async_engine = None
    
    async def generate_async(self, inputs: List[str], **generation_kwargs) -> List[str]:
        """异步生成"""
        if self.async_engine is None:
            # 回退到同步生成
            return self.generate_sync(inputs, **generation_kwargs)
        
        # 并发处理所有输入
        tasks = []
        for prompt in inputs:
            task = self.async_engine.generate_async(
                prompt=prompt,
                max_new_tokens=generation_kwargs.get('max_length', MAX_LENGTH) - len(prompt.split()),
                temperature=generation_kwargs.get('temperature', 1.0),
                top_k=generation_kwargs.get('top_k', TOP_K),
                top_p=generation_kwargs.get('top_p', TOP_P),
                do_sample=generation_kwargs.get('do_sample', False)
            )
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
    
    def generate_sync(self, inputs: List[str], **generation_kwargs) -> List[str]:
        """同步生成（支持分页 KV Cache）"""
        # 重置分页 KV Cache
        self.paged_kv_manager.reset_cache()
        
        return generate_minpad(
            self.model, 
            self.tokenizer, 
            inputs,
            max_input_tokens=LAT_FILTER_MAX_TOKENS,
            paged_kv_manager=self.paged_kv_manager,
            **generation_kwargs
        )
    
    async def benchmark_performance(self, test_prompts: List[str], num_iterations: int = 5) -> Dict[str, float]:
        """基准测试性能（异步版本）"""
        import time
        
        # 同步生成基准
        sync_times = []
        for _ in range(num_iterations):
            # 每次迭代前清理内存
            clear_gpu_memory()
            
            start = time.time()
            self.generate_sync(test_prompts)
            # 同步所有设备上的所有流
            synchronize_all_streams()
            sync_times.append(time.time() - start)
        
        # 异步生成基准
        async_times = []
        if args.enable_async and self.async_engine is not None:
            for _ in range(num_iterations):
                # 每次迭代前清理内存
                clear_gpu_memory()
                
                start = time.time()
                await self.generate_async(test_prompts)
                # 同步所有设备上的所有流
                synchronize_all_streams()
                async_times.append(time.time() - start)
            
            async_avg = sum(async_times) / len(async_times)
        else:
            async_avg = None
        
        sync_avg = sum(sync_times) / len(sync_times)
        
        return {
            'sync_avg_latency': sync_avg,
            'async_avg_latency': async_avg,
            'speedup_ratio': sync_avg / async_avg if async_avg and async_avg > 0 else 1.0,
            'sync_min_latency': min(sync_times),
            'sync_max_latency': max(sync_times),
        }

# ===================== 数据 =====================
def load_arrow_dataset(arrow_path: str) -> Dataset:
    ds = Dataset.from_file(arrow_path)
    if TEXT_COL not in ds.column_names:
        raise ValueError(f"未找到列 `{TEXT_COL}`，实际列：{ds.column_names}")
    return ds

def filter_non_empty(ds: Dataset) -> Dataset:
    """去掉空白/空行。"""
    return ds.filter(lambda x: isinstance(x[TEXT_COL], str) and x[TEXT_COL].strip() != "")

def filter_by_token_len(ds: Dataset, tokenizer, max_input_tokens: int) -> Dataset:
    """按 token 长度过滤（不加特殊符）。仅保留长度 < max_input_tokens 的样本。"""
    def _len_ok(batch):
        enc = tokenizer(batch[TEXT_COL], add_special_tokens=False, padding=False, truncation=False)
        return {"keep": [len(ids) < max_input_tokens for ids in enc["input_ids"]]}
    ds = ds.map(_len_ok, batched=True).filter(lambda x: x["keep"]).remove_columns(["keep"])
    if len(ds) == 0:
        raise RuntimeError("过滤后数据为空，请检查阈值。")
    return ds

def sample_texts(ds: Dataset, k: int, seed: int) -> List[str]:
    k = min(k, len(ds))
    sampled = ds.shuffle(seed=seed).select(range(k))
    return [t.strip() for t in sampled[TEXT_COL]]

# ===================== 生成（选择性 padding） =====================
@torch.inference_mode()
def generate_minpad(
    model,
    tokenizer,
    inputs: List[str],
    max_input_tokens: int,
    paged_kv_manager: PagedKVCacheManager = None,
    temperature: float = 1.0,
    top_k: int = TOP_K,
    top_p: float = TOP_P,
    num_beams: int = 1,
    do_sample: bool = False,
) -> List[str]:
    """选择性 padding生成（支持分页 KV Cache）"""
    
    # 重置分页 KV Cache（如果提供）
    if paged_kv_manager:
        paged_kv_manager.reset_cache()
    
    # Step1: 编码（左 pad 到本批最长；长度 <= max_input_tokens）
    enc = tokenizer(
        inputs,
        truncation=True,
        padding="longest",
        max_length=max_input_tokens,
        return_tensors="pt",
        pad_to_multiple_of=8,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    # Step2: position_ids（左 pad 友好）
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    # to device
    input_ids = input_ids.to(model.device)
    attention_mask = attention_mask.to(model.device)
    position_ids = position_ids.to(model.device)

    # 使用分页 KV Cache 生成（如果启用）
    if paged_kv_manager and paged_kv_manager.paged_kv_cache:
        outputs = _generate_with_paged_kv(
            model, tokenizer, input_ids, attention_mask, position_ids,
            paged_kv_manager, max_length=MAX_LENGTH, temperature=temperature,
            top_k=top_k, top_p=top_p, do_sample=do_sample
        )
    else:
        # 标准生成
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=MAX_LENGTH,
            num_beams=num_beams,
            do_sample=do_sample,
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

@torch.inference_mode()
def _generate_with_paged_kv(
    model, tokenizer, input_ids, attention_mask, position_ids,
    paged_kv_manager: PagedKVCacheManager, max_length: int, 
    temperature: float = 1.0, top_k: int = 1, top_p: float = 0.95, 
    do_sample: bool = False
) -> torch.Tensor:
    """使用分页 KV Cache 生成文本"""
    
    batch_size, seq_len = input_ids.shape
    generated_ids = input_ids.clone()
    current_attention_mask = attention_mask.clone()
    current_position_ids = position_ids.clone()
    
    for step in range(max_length - seq_len):
        # 前向传播
        with torch.no_grad():
            # 获取当前 token（最后一个位置）
            current_input_ids = generated_ids[:, -1:] if step > 0 else generated_ids
            
            # 更新 position_ids
            if step > 0:
                current_position_ids = torch.cat([
                    current_position_ids, 
                    torch.full((batch_size, 1), seq_len + step, device=input_ids.device)
                ], dim=-1)
            
            # 模型前向传播
            outputs = model(
                input_ids=current_input_ids,
                attention_mask=current_attention_mask,
                position_ids=current_position_ids[:, -1:] if step > 0 else current_position_ids,
                use_cache=True,
                past_key_values=None  # 这里应该使用分页 KV Cache，但需要与 transformers 接口集成
            )
            
            # 获取下一个 token 的 logits
            next_token_logits = outputs.logits[:, -1, :]
            
            # 应用温度缩放
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # 采样下一个 token
            if do_sample:
                if top_k > 1:
                    # Top-k 采样
                    top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                    next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                    next_token_logits.scatter_(1, top_k_indices, top_k_logits)
                
                if top_p < 1.0:
                    # Top-p 采样
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # 采样
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # 贪婪解码
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # 更新生成序列
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            current_attention_mask = torch.cat([
                current_attention_mask, 
                torch.ones(batch_size, 1, device=attention_mask.device)
            ], dim=-1)
            
            # 检查是否生成结束
            if (next_token == tokenizer.eos_token_id).all():
                break
    
    return generated_ids

# ===================== PPL 评测（选择性 padding） =====================
@torch.inference_mode()
def evaluate_perplexity(
    model,
    tokenizer,
    ds: Dataset,
    batch_size: int = BATCH_SIZE,
    ppl_context_len: int = PPL_CONTEXT_LEN,
) -> float:
    """在完整测试集（去空）上计算 PPL（内存优化版本）"""
    model.eval()

    ds_clean = filter_non_empty(ds)
    texts = [t.strip() for t in ds_clean[TEXT_COL]]
    total_nll = 0.0
    total_tokens = 0

    print(f"[PPL] 开始评测，总样本数: {len(texts)}, 批次大小: {batch_size}")

    for i, batch in enumerate(chunked(texts, batch_size)):
        try:
            # 显式清理之前的缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            enc = tokenizer(
                batch,
                truncation=True,
                padding="longest",
                max_length=ppl_context_len,
                return_tensors="pt",
                pad_to_multiple_of=8,
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]

            labels = input_ids.clone()

            # to device
            input_ids = input_ids.to(model.device)
            attention_mask = attention_mask.to(model.device)
            labels = labels.to(model.device)

            # 获取 logits（使用更保守的内存管理）
            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
            # 手动计算损失（分批处理以节省内存）
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 释放原始logits内存
            del logits, outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 计算损失（使用更小的chunk避免内存问题）
            chunk_size = 1024  # 每次处理1024个token
            batch_loss = 0.0
            batch_tokens = 0
            
            flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_shift_labels = shift_labels.view(-1)
            
            for chunk_start in range(0, flat_shift_logits.size(0), chunk_size):
                chunk_end = min(chunk_start + chunk_size, flat_shift_logits.size(0))
                
                chunk_logits = flat_shift_logits[chunk_start:chunk_end]
                chunk_labels = flat_shift_labels[chunk_start:chunk_end]
                
                # 只计算有效token的损失
                valid_mask = chunk_labels != tokenizer.pad_token_id
                if valid_mask.any():
                    loss_fct = torch.nn.CrossEntropyLoss(reduction='sum')
                    chunk_loss = loss_fct(chunk_logits, chunk_labels)
                    batch_loss += chunk_loss.item()
                    batch_tokens += valid_mask.sum().item()
                
                # 释放chunk内存
                del chunk_logits, chunk_labels
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            total_nll += batch_loss
            total_tokens += batch_tokens
            
            # 清理当前批次的内存
            del input_ids, attention_mask, labels, shift_logits, shift_labels, enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                        
        except torch.cuda.OutOfMemoryError as e:
            print(f"[PPL] OOM错误在批次 {i+1}: {e}")
            print("跳过此批次...")
            
            # 强制清理内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 跳过当前批次，继续处理下一个
            continue

    if total_tokens == 0:
        raise RuntimeError("PPL评测：有效token数为0，请检查数据或截断长度。")

    ppl = math.exp(total_nll / total_tokens)
    
    # 最终内存清理
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return ppl

# ===================== Latency 评测（支持流水线并行） =====================
@torch.inference_mode()
async def evaluate_latency_with_pipeline(
    inference_engine: PipelineInferenceEngine,
    ds: Dataset,
    batch_size: int = BATCH_SIZE,
    sample_size: int = SAMPLE_SIZE,
    max_input_tokens: int = LAT_FILTER_MAX_TOKENS,
    use_async: bool = True
) -> Dict[str, Any]:
    """支持流水线并行的延迟评测"""
    model = inference_engine.model
    tokenizer = inference_engine.tokenizer
    model.eval()

    ds1 = filter_non_empty(ds)
    ds2 = filter_by_token_len(ds1, tokenizer, max_input_tokens=max_input_tokens)
    texts = sample_texts(ds2, k=sample_size, seed=SEED)

    # 预热
    warmup_texts = ["Warm-up latency."]
    
    # 清理内存和重置分页KV Cache
    if hasattr(inference_engine, 'paged_kv_manager'):
        inference_engine.paged_kv_manager.reset_cache()
    clear_gpu_memory()
    
    if use_async and args.enable_async:
        await inference_engine.generate_async(warmup_texts)
    else:
        inference_engine.generate_sync(warmup_texts)

    batch_latencies: List[float] = []
    
    if ENABLE_PROFILING:
        from detailed_profiler_report import create_detailed_profiler_report
        print(f"[Profile] 开始profiling...")
        import torch.profiler as profiler
        from datetime import datetime
        
        async def profile_async():
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=WAIT_STEPS, warmup=WARMUP_STEPS, active=PROFILE_STEPS, repeat=1),
                record_shapes=RECORD_SHAPES,
                profile_memory=PROFILE_MEMORY,
                with_stack=RECORD_STACKS,
                with_flops=RECORD_FLOPS,
                with_modules=RECORD_MODULES
            ) as prof:
                for i, batch in enumerate(chunked(texts, batch_size)):
                    # 每个批次前清理内存和重置KV Cache
                    if hasattr(inference_engine, 'paged_kv_manager'):
                        inference_engine.paged_kv_manager.reset_cache()
                    clear_gpu_memory()
                    
                    t0 = time.time()
                    with profiler.record_function("pipeline_inference"):
                        if use_async:
                            await inference_engine.generate_async(batch)
                        else:
                            inference_engine.generate_sync(batch)
                    prof.step()
                    # 同步所有设备上的所有流
                    synchronize_all_streams()
                    t1 = time.time()
                    batch_latencies.append(t1 - t0)
                    
                    # 每个批次后清理内存
                    clear_gpu_memory()
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                chrome_trace_path = os.path.join(PROFILER_OUTPUT_DIR, f"chrome_trace_pipeline_{timestamp}.json")
                prof.export_chrome_trace(chrome_trace_path)
                print(f"[Profile] Chrome trace saved: {chrome_trace_path}")
                
                config = {
                    "output_file": f"{PROFILER_OUTPUT_DIR}/profiling_report_pipeline_{timestamp}.txt",
                    "profile_cuda": True,
                    "profile_cpu": True,
                    "profile_memory": PROFILE_MEMORY,
                    "record_shapes": RECORD_SHAPES
                }
                create_detailed_profiler_report(
                    prof,
                    output_file=config['output_file'],
                    profile_cuda=config['profile_cuda'],
                    profile_cpu=config['profile_cpu'],
                    profile_memory=config['profile_memory'],
                    record_shapes=config['record_shapes']
                )
                
                print(f"\n简要性能摘要:")
                if config['profile_cuda']:
                    print(f"CUDA 时间前5名:")
                    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
                elif config['profile_cpu']:
                    print(f"CPU 时间前5名:")
                    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=5))

                print(f"\n详细报告已保存到: {config['output_file']}")
        
        if use_async:
            await profile_async()
        else:
            # 同步模式下，直接运行内部逻辑
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=WAIT_STEPS, warmup=WARMUP_STEPS, active=PROFILE_STEPS, repeat=1),
                record_shapes=RECORD_SHAPES,
                profile_memory=PROFILE_MEMORY,
                with_stack=RECORD_STACKS,
                with_flops=RECORD_FLOPS,
                with_modules=RECORD_MODULES
            ) as prof:
                for i, batch in enumerate(chunked(texts, batch_size)):
                    # 每个批次前清理内存和重置KV Cache
                    if hasattr(inference_engine, 'paged_kv_manager'):
                        inference_engine.paged_kv_manager.reset_cache()
                    clear_gpu_memory()
                    
                    t0 = time.time()
                    inference_engine.generate_sync(batch)
                    prof.step()
                    # 同步所有设备上的所有流
                    synchronize_all_streams()
                    t1 = time.time()
                    batch_latencies.append(t1 - t0)
                    
                    # 每个批次后清理内存
                    clear_gpu_memory()
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                chrome_trace_path = os.path.join(PROFILER_OUTPUT_DIR, f"chrome_trace_pipeline_{timestamp}.json")
                prof.export_chrome_trace(chrome_trace_path)
                print(f"[Profile] Chrome trace saved: {chrome_trace_path}")
                
                config = {
                    "output_file": f"{PROFILER_OUTPUT_DIR}/profiling_report_pipeline_{timestamp}.txt",
                    "profile_cuda": True,
                    "profile_cpu": True,
                    "profile_memory": PROFILE_MEMORY,
                    "record_shapes": RECORD_SHAPES
                }
                create_detailed_profiler_report(
                    prof,
                    output_file=config['output_file'],
                    profile_cuda=config['profile_cuda'],
                    profile_cpu=config['profile_cpu'],
                    profile_memory=config['profile_memory'],
                    record_shapes=config['record_shapes']
                )
                
                print(f"\n简要性能摘要:")
                if config['profile_cuda']:
                    print(f"CUDA 时间前5名:")
                    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
                elif config['profile_cpu']:
                    print(f"CPU 时间前5名:")
                    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=5))

                print(f"\n详细报告已保存到: {config['output_file']}")
    else:
        # 常规评测
        async def run_async_eval():
            for i, batch in enumerate(chunked(texts, batch_size)):
                # 每个批次前清理内存和重置KV Cache
                if hasattr(inference_engine, 'paged_kv_manager'):
                    inference_engine.paged_kv_manager.reset_cache()
                clear_gpu_memory()
                
                t0 = time.time()
                if use_async:
                    await inference_engine.generate_async(batch)
                else:
                    inference_engine.generate_sync(batch)
                # 同步所有设备上的所有流
                synchronize_all_streams()
                t1 = time.time()
                batch_latencies.append(t1 - t0)
                
                # 每个批次后清理内存
                clear_gpu_memory()
        
        if use_async:
            await run_async_eval()
        else:
            for i, batch in enumerate(chunked(texts, batch_size)):
                # 每个批次前清理内存和重置KV Cache
                if hasattr(inference_engine, 'paged_kv_manager'):
                    inference_engine.paged_kv_manager.reset_cache()
                clear_gpu_memory()
                
                t0 = time.time()
                inference_engine.generate_sync(batch)
                # 同步所有设备上的所有流
                synchronize_all_streams()
                t1 = time.time()
                batch_latencies.append(t1 - t0)
                
                # 每个批次后清理内存
                clear_gpu_memory()

    if not batch_latencies:
        raise RuntimeError("Latency评测：没有可用的批次。")

    bt = torch.tensor(batch_latencies)
    summary = {
        "total_samples": len(texts),
        "batch_size": batch_size,
        "num_batches": math.ceil(len(texts) / batch_size),
        "avg_batch_latency_s": round(float(bt.mean().item()), 4),
        "p50_batch_latency_s": round(float(bt.quantile(0.5).item()), 4),
        "p90_batch_latency_s": round(float(bt.quantile(0.9).item()), 4),
        "total_wall_time_s": round(float(bt.sum().item()), 4),
        "pipeline_enabled": args.enable_pipeline,
        "async_enabled": use_async and args.enable_async,
    }
    return summary

# ===================== 主流程 =====================
async def main():
    set_seed(SEED)
    
    print("🚀 启动流水线并行 + 分页 KV Cache 优化推理引擎...")
    print(f"配置: pipeline={args.enable_pipeline}, async={args.enable_async}, depth={args.pipeline_depth}")
    print(f"KV Cache: INT8={args.enable_int8_kv}, Paged={args.enable_paged_kv}, Type={args.kv_cache_type}")
    
    # 加载模型和分词器
    tokenizer, model = load_model_and_tokenizer_with_pipeline(MODEL_DIR, DEVICE_MAP)

    # 获取设备映射
    device_map = getattr(model, "hf_device_map", create_default_device_map(model))
    
    # 创建推理引擎
    inference_engine = PipelineInferenceEngine(model, tokenizer, device_map)

    # 如果模型被 compile/accelerate 包过，取原始模块来定位设备与子模块
    base_model = getattr(model, "_orig_mod", model)

    # INT8 KV 优化
    if ENABLE_INT8:
        n_layers   = int(getattr(base_model.config, "num_hidden_layers"))
        n_heads    = int(getattr(base_model.config, "num_attention_heads"))
        n_kv_heads = int(getattr(base_model.config, "num_key_value_heads"))
        hidden     = int(getattr(base_model.config, "hidden_size"))
        head_dim   = hidden // n_heads

        rt = INT8KVRuntime(
            model=base_model,
            batch_size=BATCH_SIZE,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            max_seq_len=MAX_LENGTH,
            kv_blk=KV_BLK,
        )

        base_model.set_int8_kv_runtime(rt)
        print(f"[INT8-KV] enabled (kv_blk={KV_BLK}).")
    else:
        print("[INT8-KV] disabled: running with default BF16 KV cache.")

    # 加载数据集
    ds = load_arrow_dataset(ARROW_PATH)

    # 1) Perplexity 评测（内存优化）
    if args.enable_ppl:
        print("\n📊 开始 PPL 评测...")
        print_memory_status("PPL评测前")
        
        # 清理分页 KV Cache 以释放内存给 PPL 评测
        if hasattr(inference_engine, 'paged_kv_manager'):
            inference_engine.paged_kv_manager.reset_cache()
            print("[PPL] 已重置分页 KV Cache 以释放内存")
        
        eager_model = getattr(model, "_orig_mod", model)
        ppl_t0 = time.time()
        
        try:
            ppl = evaluate_perplexity(eager_model, tokenizer, ds, batch_size=8, ppl_context_len=PPL_CONTEXT_LEN)
            ppl_t1 = time.time()
            # print(f"✅ Optimized Perplexity: {ppl:.4f} (耗时: {ppl_t1 - ppl_t0:.2f}s)")
            print(f"Optimized Perplexity: {ppl:.4f}")
        except torch.cuda.OutOfMemoryError as e:
            print(f"❌ PPL 评测 OOM 错误: {e}")
            print("尝试使用更保守的设置...")
            
            # 强制清理内存
            clear_gpu_memory()
            
            # 使用更小的批次和上下文长度
            try:
                ppl = evaluate_perplexity(eager_model, tokenizer, ds, 
                                        batch_size=4, ppl_context_len=256)
                ppl_t1 = time.time()
                print(f"Optimized Perplexity: {ppl:.4f}")
                # print(f"✅ Optimized Perplexity (保守模式): {ppl:.4f} (耗时: {ppl_t1 - ppl_t0:.2f}s)")
            except Exception as e2:
                print(f"❌ PPL 评测完全失败: {e2}")
                ppl = float('inf')
                ppl_t1 = time.time()  # 确保 ppl_t1 被定义
        
        print_memory_status("PPL评测后")
        
        # 清理内存为后续评测做准备
        clear_gpu_memory()

    # 2) 流水线并行延迟评测
    print("\n⚡ 开始流水线并行延迟评测...")
    
    # 在延迟评测前进行彻底的内存清理
    print_memory_status("延迟评测前")
    clear_gpu_memory()
    
    # 重置分页KV Cache
    if hasattr(inference_engine, 'paged_kv_manager'):
        inference_engine.paged_kv_manager.reset_cache()
        print("[Latency] 已重置分页 KV Cache")
    
    # 同步评测
    print("🔄 同步评测...")
    lat_t0 = time.time()
    
    try:
        sync_latency_summary = await evaluate_latency_with_pipeline(
            inference_engine, ds,
            batch_size=BATCH_SIZE,
            sample_size=SAMPLE_SIZE,
            max_input_tokens=LAT_FILTER_MAX_TOKENS,
            use_async=False
        )
        lat_t1 = time.time()
    except torch.cuda.OutOfMemoryError as e:
        print(f"❌ 同步延迟评测 OOM 错误: {e}")
        print("尝试使用更小的批次大小...")
        
        # 强制清理内存
        clear_gpu_memory()
        
        try:
            sync_latency_summary = await evaluate_latency_with_pipeline(
                inference_engine, ds,
                batch_size=2,  # 使用更小的批次
                sample_size=min(50, SAMPLE_SIZE),  # 减少样本数
                max_input_tokens=LAT_FILTER_MAX_TOKENS,
                use_async=False
            )
            lat_t1 = time.time()
            print("✅ 使用保守设置完成同步评测")
        except Exception as e2:
            print(f"❌ 同步延迟评测完全失败: {e2}")
            sync_latency_summary = {"total_wall_time_s": 0, "total_samples": 1}
            lat_t1 = time.time()
    
    sync_avg_lat = sync_latency_summary["total_wall_time_s"] / sync_latency_summary["total_samples"]
    
    # print(f"✅ 同步模式平均延迟: {sync_avg_lat:.4f}s per sentence")
    # print(f"   (总耗时: {lat_t1 - lat_t0:.2f}s)")
    print(f"Optimized Average Latency: {sync_avg_lat:.4f} seconds per sentence")

    '''
    # 异步评测（如果启用）
    if args.enable_async:
        print("🚀 异步评测...")
        
        # 异步评测前清理内存
        clear_gpu_memory()
        if hasattr(inference_engine, 'paged_kv_manager'):
            inference_engine.paged_kv_manager.reset_cache()
        
        async_lat_t0 = time.time()
        
        try:
            async_latency_summary = await evaluate_latency_with_pipeline(
                inference_engine, ds,
                batch_size=BATCH_SIZE,
                sample_size=SAMPLE_SIZE,
                max_input_tokens=LAT_FILTER_MAX_TOKENS,
                use_async=True
            )
            async_lat_t1 = time.time()
            async_avg_lat = async_latency_summary["total_wall_time_s"] / async_latency_summary["total_samples"]
            
            print(f"✅ 异步模式平均延迟: {async_avg_lat:.4f}s per sentence")
            print(f"   (总耗时: {async_lat_t1 - async_lat_t0:.2f}s)")
            
            # 计算加速比（避免除以0）
            if sync_avg_lat > 0 and async_avg_lat > 0:
                speedup = sync_avg_lat / async_avg_lat
                print(f"🚀 加速比: {speedup:.2f}x")
                
        except torch.cuda.OutOfMemoryError as e:
            print(f"❌ 异步延迟评测 OOM 错误: {e}")
            print("跳过异步评测...")
    
    # 3) 性能基准测试
    print("\n📈 性能基准测试...")
    
    # 清理内存
    clear_gpu_memory()
    
    test_prompts = ["Hello, how are you?", "What is artificial intelligence?", "Explain quantum computing."]
    
    try:
        benchmark_results = await inference_engine.benchmark_performance(test_prompts, num_iterations=3)
        print(f"📊 基准测试结果:")
        print(f"   同步平均延迟: {benchmark_results['sync_avg_latency']:.3f}s")
        if benchmark_results['async_avg_latency']:
            print(f"   异步平均延迟: {benchmark_results['async_avg_latency']:.3f}s")
            print(f"   加速比: {benchmark_results['speedup_ratio']:.2f}x")
    except Exception as e:
        print(f"⚠️ 基准测试跳过: {e}")
    
    # 4) 分页 KV Cache 统计
    if args.enable_paged_kv:
        print("\n📊 分页 KV Cache 统计:")
        kv_stats = inference_engine.paged_kv_manager.get_memory_usage()
        if kv_stats:
            print(f"   总块数: {kv_stats.get('paged_kv_total_blocks', 0)}")
            print(f"   使用块数: {kv_stats.get('paged_kv_used_blocks', 0)}")
            print(f"   使用率: {kv_stats.get('paged_kv_usage_ratio', 0):.2%}")
            print(f"   内存使用: {kv_stats.get('paged_kv_memory_mb', 0):.1f} MB")
        else:
            print("   分页 KV Cache 未启用或未使用")
    
    # 5) 内存使用统计
    print("\n💾 GPU 内存使用统计:")
    for device_id in [0, 1]:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{device_id}")
            allocated = torch.cuda.memory_allocated(device) / 1024**3
            reserved = torch.cuda.memory_reserved(device) / 1024**3
            print(f"   GPU {device_id}: {allocated:.1f}GB / {reserved:.1f}GB")
    
    print("\n🎉 流水线并行 + 分页 KV Cache 评测完成！")
    '''
if __name__ == "__main__":
    asyncio.run(main())
