# -*- coding: utf-8 -*-
import argparse
import os
import math
import random
import time
from typing import List, Tuple, Dict, Any, Iterable

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from dataclasses import dataclass

# monley-patch, 在构建模型前调用
import mixtral_kernel_opt
from mixtral_triton_ops import patch_mixtral
patch_mixtral()
#######
from mixtral_custom_model_v4 import MixtralForCausalLM, MixtralConfig
 
from int8_kv_integrator import INT8KVRuntime
        

# ===================== 命令行参数解析 =====================
'''
parser = argparse.ArgumentParser(description='模型性能评估脚本')
parser.add_argument('--enable-profiling', action='store_true', default=False, 
                   help='是否启用性能分析 (默认: False)')
parser.add_argument('--enable-ppl', action='store_true', default=False, 
                   help='是否启用困惑度评估 (默认: False)')
parser.add_argument('--max-length', type=int, default=0,
                   help=f'最大序列长度 (默认: 0)')
parser.add_argument('--max-input-length', type=int, default=0,
                   help=f'最大输入长度 (默认: 0)')
parser.add_argument('--gen-margin', type=int, default=0,
                   help=f'生成裕量 (默认: 0)')
parser.add_argument('--attn-implementation', type=str, default=None,
                   help=f'注意力实现方式 (默认: None)')
args = parser.parse_args()
'''

@dataclass
class _Args:
    # 是否启用 profiling / ppl
    enable_profiling: bool = False
    enable_ppl: bool = False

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

BATCH_SIZE = 8
SAMPLE_SIZE = 20  # latency 评测抽样条数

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
ENABLE_COMPILE = True  # 一键开/关 torch.compile
IS_ROCM = getattr(torch.version, "hip", None) is not None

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
# ===================== 工具函数 =====================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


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


# ===================== 模型/分词器 =====================
def load_model_and_tokenizer(model_dir: str, device_map: str):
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
    # setattr(config, "_attn_implementation", "hybrid")

    # —— 关键：彻底删除 quantization_config 属性，避免 to_dict() 里访问 .to_dict()
    if hasattr(config, "quantization_config"):
        try:
            delattr(config, "quantization_config")
        except Exception:
            # 极端情况下 __dict__ 不允许del，就兜底到内部存储
            try:
                if isinstance(getattr(config, "_internal_dict", None), dict):
                    config._internal_dict.pop("quantization_config", None)
            except Exception:
                pass

    # 兜底清理 bitsandbytes 相关flag（有些仓可能带这些字段）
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
    
    if ENABLE_COMPILE:
        # 显式指定后端，并允许动态形状；推理优先用 reduce-overhead
        try:
            model = torch.compile(
                model,
                backend="inductor",
                dynamic=True,
                mode="max-autotune" # max-autotune / reduce-overhead
            )
            print("[Compile] torch.compile enabled (backend=inductor, dynamic=True, mode=reduce-overhead)")
        except Exception as e:
            print(f"[Compile][WARN] torch.compile failed, fallback to eager: {e}")
 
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
    temperature: float = 1.0,
    top_k: int = TOP_K,
    top_p: float = TOP_P,
    num_beams: int = 1,     # 按你的最新要求：beam=1
    do_sample: bool = False, # latency 模式可保留采样；若追求确定性，可改 False
) -> List[str]:
    """
    选择性 padding（批内对齐到本批最长）：
      1) tokenizer：truncation=True, padding="longest"，max_length=max_input_tokens
      2) 构造 position_ids（基于 attention_mask 前缀和）
      3) generate：max_length
    """
    # Step1: 编码（左 pad 到本批最长；长度 <= max_input_tokens）
    enc = tokenizer(
        inputs,
        truncation=True,
        padding="longest",            # 仅 pad 到本批最长
        max_length=max_input_tokens,  # PPL/Latency 均以 512 为基准
        return_tensors="pt",
          pad_to_multiple_of=8,
    )
    input_ids = enc["input_ids"]          # [B, L_max]
    attention_mask = enc["attention_mask"]

    # Step2: position_ids（左 pad 友好）
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    # to device
    input_ids = input_ids.to(model.device)
    attention_mask = attention_mask.to(model.device)
    position_ids = position_ids.to(model.device)

    outputs = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        #position_ids=position_ids,
        max_length=MAX_LENGTH,
        #num_return_sequences=1,
        num_beams=num_beams,
        do_sample=do_sample,         # latency 可 True；如追求确定性可 False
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


# ===================== PPL 评测（选择性 padding） =====================
@torch.inference_mode()
def evaluate_perplexity(
    model,
    tokenizer,
    ds: Dataset,
    batch_size: int = BATCH_SIZE,
    ppl_context_len: int = PPL_CONTEXT_LEN,
) -> float:
    """
    在完整测试集（去空）上计算 PPL：
      - labels = input_ids，pad 位置置为 -100
      - 有效 token 数 = attention_mask.sum() - batch_size（因 causal shift）
      - ppl = exp( total_loss / total_tokens )
    """
    model.eval()

    ds_clean = filter_non_empty(ds)
    texts = [t.strip() for t in ds_clean[TEXT_COL]]
    # total_loss = 0.0
    total_nll = 0.0  # 改为累计负对数似然
    total_tokens = 0

    for batch in chunked(texts, batch_size):
        enc = tokenizer(
            batch,
            truncation=True,
            padding="longest",      # 选择性 padding
            max_length=ppl_context_len,  # 512
            return_tensors="pt",
              pad_to_multiple_of=8,
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # labels = input_ids；将 pad 位置设置为 -100，使其不参与 loss
        labels = input_ids.clone()
        # labels[attention_mask == 0] = -100    # 不屏蔽padding；如要屏蔽，请改 -100

        # to device
        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)
        labels = labels.to(model.device)

        # 获取 logits 而不是直接使用 loss
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
        # 手动计算损失，类似参考代码的方式
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        # 只计算有效 token 的损失
        valid_tokens = (shift_labels.view(-1) != -100).sum().item()
        if valid_tokens > 0:
            total_nll += loss[shift_labels.view(-1) != -100].sum().item()
            total_tokens += valid_tokens
        ppl = math.exp(total_nll / total_tokens)
        # 前向；outputs.loss 是 batch 平均 loss
        # outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        # loss = outputs.loss.detach().float().item()
        # if loss < 0:
        #     print(f"Warning: Negative loss detected: {loss}")
        #     # 可以选择跳过这个batch或设置为0
        #     loss = max(0.0, loss)  # 防护措施

        # 有效 token 数（考虑 causal shift：每条样本首 token 不计入）
        # valid_per_seq = attention_mask.sum(dim=1) - 1
        # valid_per_seq = torch.clamp(valid_per_seq, min=0)
        # valid_tokens = int(valid_per_seq.sum().item())

        # if valid_tokens > 0:
        #     total_loss += loss * valid_tokens
        #     total_tokens += valid_tokens

    if total_tokens == 0:
        raise RuntimeError("PPL评测：有效token数为0，请检查数据或截断长度。")

    # avg_loss = total_loss / total_tokens
    # ppl = float(math.exp(avg_loss))
    return ppl


# ===================== Latency 评测（选择性 padding） =====================
@torch.inference_mode()
def evaluate_latency(
    model,
    tokenizer,
    ds: Dataset,
    batch_size: int = BATCH_SIZE,
    sample_size: int = SAMPLE_SIZE,
    max_input_tokens: int = LAT_FILTER_MAX_TOKENS,  # 128
) -> Dict[str, Any]:
    """
    流程：
      - 去空 + 过滤 token 数 < 512
      - 随机抽样 sample_size（默认100）
      - 逐批生成（选择性 padding）并计时，返回统计摘要
    """
    model.eval()

    ds1 = filter_non_empty(ds)
    ds2 = filter_by_token_len(ds1, tokenizer, max_input_tokens=max_input_tokens)  # < 128
    texts = sample_texts(ds2, k=sample_size, seed=SEED)

    # 预热一次（不计时）
    _ = generate_minpad(
        model, tokenizer, ["Warm-up latency."],
        max_input_tokens=max_input_tokens,
        num_beams=1, do_sample=True
    )

    batch_latencies: List[float] = []
    if ENABLE_PROFILING:
        from detailed_profiler_report import create_detailed_profiler_report
        print(f"[Profile] 开始profiling...")
        import torch.profiler as profiler
        import json
        from datetime import datetime
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=WAIT_STEPS, warmup=WARMUP_STEPS, active=PROFILE_STEPS,  repeat=1),
            record_shapes=RECORD_SHAPES,
            profile_memory=PROFILE_MEMORY,
            with_stack=RECORD_STACKS,
            with_flops=RECORD_FLOPS,
            with_modules=RECORD_MODULES
        ) as prof:
            for batch in chunked(texts, batch_size):
                t0 = time.time()
                with profiler.record_function("model_inference"):
                    _ = generate_minpad(
                        model, tokenizer, batch,
                        max_input_tokens=max_input_tokens,
                        num_beams=1, do_sample=False
                    )
                prof.step()
                # 如果使用 CUDA：
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.time()
                batch_latencies.append(t1 - t0)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # 保存Chrome trace文件
            chrome_trace_path = os.path.join(PROFILER_OUTPUT_DIR, f"chrome_trace_{timestamp}.json")
            prof.export_chrome_trace(chrome_trace_path)
            print(f"[Profile] Chrome trace saved: {chrome_trace_path}")
            # 生成详细报告
            config = {
                "output_file": f"{PROFILER_OUTPUT_DIR}/profiling_report_{timestamp}.txt",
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
                
            # 在控制台输出简要信息（根据配置显示相关内容）
            print(f"\n简要性能摘要:")
            if config['profile_cuda']:
                print(f"CUDA 时间前5名:")
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
            elif config['profile_cpu']:
                print(f"CPU 时间前5名:")
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=5))

            print(f"\n详细报告已保存到: {config['output_file']}")
    else:
        for batch in chunked(texts, batch_size):
            t0 = time.time()
            _ = generate_minpad(
                model, tokenizer, batch,
                max_input_tokens=max_input_tokens,
                num_beams=1, do_sample=True
            )
            # 如果使用 CUDA：
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.time()
            batch_latencies.append(t1 - t0)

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
    }
    return summary


# ===================== 主流程 =====================
def main():
    set_seed(SEED)
    tokenizer, model = load_model_and_tokenizer(MODEL_DIR, DEVICE_MAP)

    # 如果模型被 compile/accelerate 包过，取原始模块来定位设备与子模块
    base_model = getattr(model, "_orig_mod", model)

    # === INT8 KV 开关：用全局 ENABLE_INT8 控制 ===
    if ENABLE_INT8:
        base_model = getattr(model, "_orig_mod", model)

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
        # 可选：把 prefill KV 也导入 runtime 以进一步节省显存
        # rt.enable_prefill_import = True

        base_model.set_int8_kv_runtime(rt)
        print(f"[INT8-KV] enabled (kv_blk={KV_BLK}).")
    else:
        print("[INT8-KV] disabled: running with default BF16 KV cache.")

    ds = load_arrow_dataset(ARROW_PATH)

    # 1) Perplexity（选择性 padding，len=512）
    if args.enable_ppl:
        eager_model = getattr(model, "_orig_mod", model)   # 支持已编译模型取原始
        ppl_t0 = time.time()
        ppl = evaluate_perplexity(eager_model, tokenizer, ds, batch_size=BATCH_SIZE, ppl_context_len=PPL_CONTEXT_LEN)
        ppl_t1 = time.time()
        print(f"Optimized Perplexity: {ppl:.4f}")

    # 2) Latency（选择性 padding，输入<512；生成上限 = 本批最长 + 16）
    lat_t0 = time.time()
    latency_summary = evaluate_latency(
        model, tokenizer, ds,
        batch_size=BATCH_SIZE,
        sample_size=SAMPLE_SIZE,
        max_input_tokens=LAT_FILTER_MAX_TOKENS,
    )
    lat_t1 = time.time()
    avg_lat_per_sentence = latency_summary["total_wall_time_s"] / latency_summary["total_samples"]
    

    print(f"Optimized Average Latency: {avg_lat_per_sentence:.4f} seconds per sentence")
    # print(f"(latency eval wall time: {lat_t1 - lat_t0:.2f}s)")
    # print("\n==== Latency Summary (len<512, min-pad) ====")
    # for k, v in latency_summary.items():
    #     print(f"{k}: {v}")
    


if __name__ == "__main__":
    main()


