#!/bin/bash

# 确保您的Python环境已安装所需的库 (transformers, datasets, evaluate, wandb, scikit-learn)
# 您可以使用 pip 安装:
# pip install transformers datasets evaluate wandb scikit-learn

# 设置您的数据集路径
# TRAIN_DATA_PATH="data/traindata_with_result.json"
# TEST_DATA_PATH="data/testdata_with_result.json"
# VALIDATION_DATA_PATH="data/validationdata_with_result.json"
#!/bin/bash
export PYTHONPATH=$(pwd)
# 指定可用的 GPU
export CUDA_VISIBLE_DEVICES="7"  # 替换为你想使用的 GPU ID
# 运行您的Python脚本
python train_qwen_geminipro_debug.py