#!/bin/bash
export PYTHONPATH=$(pwd)
# 指定可用的 GPU
export CUDA_VISIBLE_DEVICES="5,6,7"  # 替换为你想使用的 GPU ID
# export CUDA_VISIBLE_DEVICES="4,5,6,7"  # 替换为你想使用的 GPU ID

# 运行 Python 文件
python train_longformer_1label.py