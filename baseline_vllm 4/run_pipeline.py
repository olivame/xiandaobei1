#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
流水线并行推理引擎启动脚本
简化版本，可以直接运行
"""

import sys
import os
import asyncio

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    """主函数"""
    print("🚀 启动 Mixtral 8x7B 流水线并行推理引擎")
    print("=" * 60)
    
    try:
        # 导入并运行流水线并行版本
        from eval3_pipeline import main as pipeline_main
        asyncio.run(pipeline_main())
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("请确保所有依赖文件都在当前目录中:")
        print("- eval3_pipeline.py")
        print("- pipeline_parallel_engine.py") 
        print("- async_inference_engine.py")
        print("- communication_optimizer.py")
        return 1
        
    except Exception as e:
        print(f"❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
