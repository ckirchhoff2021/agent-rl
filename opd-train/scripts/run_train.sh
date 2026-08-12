#!/bin/bash
# OPD训练启动脚本
set -e

cd /data00/chenxiang/workspace/opd-train

# 激活conda环境
source /data00/chenxiang/miniconda/etc/profile.d/conda.sh
conda activate py312

export CUDA_VISIBLE_DEVICES=4,5,6,7
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_CACHE=/data00/chenxiang/workspace/checkpoints/

# 先启动离线模式快速验证训练流程是否正常
python src/train.py \
    --online \
    --teacher /data00/chenxiang/workspace/checkpoints/Qwen2.5-0.5B-Instruct \
    --student /data00/chenxiang/workspace/checkpoints/Qwen2.5-0.5B-Instruct \
    2>&1 | tee logs/train_$(date +%Y%m%d_%H%M%S).log
