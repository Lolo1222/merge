#!/bin/bash
export PYTHONPATH=$(pwd)
# 指定可用的 GPU
export CUDA_VISIBLE_DEVICES="3,2,1,0"  # 替换为你想使用的 GPU ID

# 运行 Python 文件
python train_roberta_sweep.py