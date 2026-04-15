#!/bin/bash

# 启动 DConv_v10c 全数据集训练的启动脚本

cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks

# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate tslib

# 创建日志目录
mkdir -p logs

# 设置日志文件
LOG_FILE="logs/DConv_v10c_training_$(date +%Y%m%d_%H%M%S).log"

echo "========================================" | tee -a $LOG_FILE
echo "开始训练 DConv_v10c 全数据集" | tee -a $LOG_FILE
echo "时间: $(date)" | tee -a $LOG_FILE
echo "日志文件: $LOG_FILE" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE

# 运行训练脚本
bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10c 2>&1 | tee -a $LOG_FILE

echo "========================================" | tee -a $LOG_FILE
echo "训练完成" | tee -a $LOG_FILE
echo "时间: $(date)" | tee -a $LOG_FILE
echo "========================================" | tee -a $LOG_FILE
