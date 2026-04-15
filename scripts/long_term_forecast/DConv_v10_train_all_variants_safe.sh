#!/bin/bash

# DConv v10 系列模型顺序训练脚本 - 训练所有三个变体（带错误处理）
# 训练顺序: v10a -> v10b -> v10c
# 包含: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Traffic, Exchange
# 特点: 权重保存到 /tmp 临时目录，不占用项目空间，带错误处理防止中断

# 激活 conda 环境
source /home/b220/miniconda3/etc/profile.d/conda.sh
conda activate tslib

export CUDA_VISIBLE_DEVICES=0

# 创建日志目录
mkdir -p logs

echo "=========================================="
echo "DConv v10 系列顺序训练（探索性训练）"
echo "训练顺序: v10a -> v10b -> v10c"
echo "权重保存到 /tmp 临时目录"
echo "开始时间: $(date)"
echo "=========================================="

# 训练函数 - 带错误处理
train_model() {
    local model_name=$1
    local dataset=$2
    local data_path=$3
    local root_path=$4
    local enc_in=$5
    local pred_len=$6
    local log_file=$7

    echo "  ${dataset} 96->${pred_len}" | tee -a $log_file

    # 使用 Python 的错误处理包装训练命令
    python -u -c "
import sys
import subprocess

try:
    cmd = [
        'python', '-u', 'run.py',
        '--task_name', 'long_term_forecast',
        '--is_training', '1',
        '--root_path', '${root_path}',
        '--data_path', '${data_path}',
        '--model_id', '${dataset}_96_${pred_len}',
        '--model', '${model_name}',
        '--data', '${dataset}' if '${dataset}' in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'] else 'custom',
        '--features', 'M',
        '--seq_len', '96',
        '--label_len', '48',
        '--pred_len', '${pred_len}',
        '--e_layers', '6',
        '--d_layers', '1',
        '--factor', '3',
        '--enc_in', '${enc_in}',
        '--dec_in', '${enc_in}',
        '--c_out', '${enc_in}',
        '--d_model', '64',
        '--d_ff', '128',
        '--dropout', '0.1',
        '--moving_avg', '25',
        '--des', 'Exp',
        '--itr', '1',
        '--learning_rate', '0.001',
        '--train_epochs', '10',
        '--patience', '3',
        '--checkpoints', '/tmp/tslib_checkpoints_${model_name}/'  # 临时目录，不占用项目空间
    ]

    result = subprocess.run(cmd, check=False, capture_output=False)

    if result.returncode != 0:
        print(f'⚠️  训练失败: ${model_name} ${dataset} 96->${pred_len}', file=sys.stderr)
        print(f'继续下一个实验...', file=sys.stderr)
    else:
        print(f'✓ 训练成功: ${model_name} ${dataset} 96->${pred_len}')

except KeyboardInterrupt:
    print(f'⚠️  用户中断训练', file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f'⚠️  发生错误: {str(e)}', file=sys.stderr)
    print(f'继续下一个实验...', file=sys.stderr)
" 2>&1 | tee -a $log_file

    return 0
}

# 训练三个变体
for model_name in DConv_v10a DConv_v10b DConv_v10c; do
  echo ""
  echo "=========================================="
  echo "开始训练模型: $model_name"
  echo "当前时间: $(date)"
  echo "=========================================="

  LOG_FILE="logs/${model_name}_all_datasets_$(date +%Y%m%d_%H%M%S).log"

  # ==================== ETTh1 ====================
  echo "训练 ETTh1 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "ETTh1" "ETTh1.csv" "./dataset/ETT-small/" "7" "$pred_len" "$LOG_FILE"
  done

  # ==================== ETTh2 ====================
  echo "训练 ETTh2 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "ETTh2" "ETTh2.csv" "./dataset/ETT-small/" "7" "$pred_len" "$LOG_FILE"
  done

  # ==================== ETTm1 ====================
  echo "训练 ETTm1 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "ETTm1" "ETTm1.csv" "./dataset/ETT-small/" "7" "$pred_len" "$LOG_FILE"
  done

  # ==================== ETTm2 ====================
  echo "训练 ETTm2 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "ETTm2" "ETTm2.csv" "./dataset/ETT-small/" "7" "$pred_len" "$LOG_FILE"
  done

  # ==================== Weather ====================
  echo "训练 Weather 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "weather" "weather.csv" "./dataset/weather/" "21" "$pred_len" "$LOG_FILE"
  done

  # ==================== Traffic ====================
  echo "训练 Traffic 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "traffic" "traffic.csv" "./dataset/traffic/" "862" "$pred_len" "$LOG_FILE"
  done

  # ==================== Exchange ====================
  echo "训练 Exchange 数据集..." | tee -a $LOG_FILE
  for pred_len in 96 192 336 720; do
    train_model "$model_name" "Exchange" "exchange_rate.csv" "./dataset/exchange_rate/" "8" "$pred_len" "$LOG_FILE"
  done

  echo "=========================================="
  echo "$model_name 训练完成"
  echo "完成时间: $(date)"
  echo "=========================================="
done

echo ""
echo "=========================================="
echo "所有模型训练完成！"
echo "结束时间: $(date)"
echo "=========================================="
