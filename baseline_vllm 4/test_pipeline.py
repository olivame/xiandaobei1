#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
流水线并行功能测试脚本
用于快速验证流水线并行是否正常工作
"""

import sys
import os
import asyncio
import time
import torch

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """测试导入是否正常"""
    print("🔍 测试导入...")
    try:
        from pipeline_parallel_engine import PipelineParallelEngine
        from async_inference_engine import AsyncInferenceEngine
        from communication_optimizer import CommunicationOptimizer
        print("✅ 所有流水线并行组件导入成功")
        return True
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False

def test_cuda_environment():
    """测试CUDA环境"""
    print("🔍 测试CUDA环境...")
    if not torch.cuda.is_available():
        print("❌ CUDA不可用")
        return False
    
    num_gpus = torch.cuda.device_count()
    print(f"✅ 检测到 {num_gpus} 个GPU")
    
    for i in range(num_gpus):
        device_name = torch.cuda.get_device_name(i)
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"   GPU {i}: {device_name} ({memory_total:.1f}GB)")
    
    return num_gpus >= 2

def test_communication_optimizer():
    """测试通信优化器"""
    print("🔍 测试通信优化器...")
    try:
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.16": 1,
            "model.norm": 1,
            "lm_head": 1
        }
        
        from communication_optimizer import CommunicationOptimizer
        optimizer = CommunicationOptimizer(device_map)
        
        # 测试异步传输
        if torch.cuda.device_count() >= 2:
            tensor = torch.randn(2, 4, 8, dtype=torch.bfloat16, device="cuda:0")
            with optimizer.async_transfer(tensor, torch.device("cuda:1")) as transferred:
                print(f"✅ 异步传输测试成功: {transferred.shape} on {transferred.device}")
        
        return True
    except Exception as e:
        print(f"❌ 通信优化器测试失败: {e}")
        return False

async def test_async_engine():
    """测试异步推理引擎（模拟）"""
    print("🔍 测试异步推理引擎...")
    try:
        from async_inference_engine import AsyncInferenceEngine, InferenceRequest, InferenceResponse
        
        # 创建模拟的请求和响应
        request = InferenceRequest(
            request_id="test_001",
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
            position_ids=torch.tensor([[0, 1, 2]]),
            max_new_tokens=10
        )
        
        response = InferenceResponse(
            request_id="test_001",
            generated_ids=torch.tensor([[4, 5, 6, 7, 8]]),
            generated_text="Test generated text",
            latency=0.1,
            tokens_per_second=50.0,
            success=True
        )
        
        print("✅ 异步推理引擎组件测试成功")
        return True
    except Exception as e:
        print(f"❌ 异步推理引擎测试失败: {e}")
        return False

def test_memory_management():
    """测试内存管理"""
    print("🔍 测试内存管理...")
    try:
        from communication_optimizer import MemoryManager
        
        device_map = {"test": 0}
        memory_manager = MemoryManager(device_map)
        
        # 获取内存使用情况
        memory_usage = memory_manager.get_memory_usage()
        print(f"✅ 内存管理测试成功")
        print(f"   当前内存使用: {memory_usage}")
        
        return True
    except Exception as e:
        print(f"❌ 内存管理测试失败: {e}")
        return False

async def run_quick_test():
    """运行快速测试"""
    print("🚀 开始流水线并行功能快速测试...")
    print("=" * 50)
    
    tests = [
        ("导入测试", test_imports),
        ("CUDA环境测试", test_cuda_environment),
        ("通信优化器测试", test_communication_optimizer),
        ("异步引擎测试", test_async_engine),
        ("内存管理测试", test_memory_management),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        try:
            if asyncio.iscoroutinefunction(test_func):
                result = await test_func()
            else:
                result = test_func()
            
            if result:
                passed += 1
                print(f"✅ {test_name} 通过")
            else:
                print(f"❌ {test_name} 失败")
        except Exception as e:
            print(f"❌ {test_name} 异常: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！流水线并行功能准备就绪。")
        print("\n📝 下一步:")
        print("   1. 运行 'python eval3_pipeline.py' 开始完整评测")
        print("   2. 或运行 'python run_pipeline.py' 使用简化启动脚本")
        return True
    else:
        print("⚠️  部分测试失败，请检查环境配置。")
        print("\n🔧 故障排除建议:")
        print("   1. 确保CUDA环境正确安装")
        print("   2. 检查PyTorch版本兼容性")
        print("   3. 确保所有依赖文件都在当前目录")
        return False

def main():
    """主函数"""
    print("🧪 流水线并行功能测试工具")
    print("用于验证流水线并行组件是否正常工作\n")
    
    try:
        success = asyncio.run(run_quick_test())
        return 0 if success else 1
    except KeyboardInterrupt:
        print("\n⚠️  测试被用户中断")
        return 1
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
