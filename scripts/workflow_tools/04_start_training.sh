#!/bin/bash
# 04_start_training.sh
# 功能: 启动后台训练并返回进程信息
# 用法: bash 04_start_training.sh <model_name> [epochs]

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 04_start_training.sh <model_name> [epochs]"
    echo "Example: bash 04_start_training.sh DConv_v11 10"
    exit 1
fi

MODEL_NAME=$1
EPOCHS=${2:-10}
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
LOG_FILE="$PROJECT_ROOT/logs/${MODEL_NAME}_train_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="/tmp/training_${MODEL_NAME}.pid"

mkdir -p "$PROJECT_ROOT/logs"

echo "=========================================="
echo "Training Launcher"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Epochs: $EPOCHS"
echo "Log: $LOG_FILE"
echo ""

# 激活环境
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate tslib

cd "$PROJECT_ROOT"

echo "🚀 Starting training in background..."

# 启动后台训练
nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96 \
  --model "$MODEL_NAME" \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 6 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --d_model 64 \
  --d_ff 256 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --train_epochs "$EPOCHS" \
  --patience 3 \
  --itr 1 > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!
echo $TRAIN_PID > "$PID_FILE"

sleep 2

# 检查进程是否还在运行
if ps -p $TRAIN_PID > /dev/null; then
    echo "✅ Training started successfully"
    echo ""
    echo "{"
    echo "  \"model\": \"$MODEL_NAME\","
    echo "  \"status\": \"running\","
    echo "  \"pid\": $TRAIN_PID,"
    echo "  \"epochs\": $EPOCHS,"
    echo "  \"log_file\": \"$LOG_FILE\","
    echo "  \"pid_file\": \"$PID_FILE\","
    echo "  \"start_time\": \"$(date '+%Y-%m-%d %H:%M:%S')\""
    echo "}"
    echo ""
    echo "=========================================="
    echo "📝 Monitor training:"
    echo "   tail -f $LOG_FILE"
    echo ""
    echo "🛑 Stop training:"
    echo "   kill $TRAIN_PID"
    echo "=========================================="
else
    echo "❌ Training failed to start"
    exit 1
fi
