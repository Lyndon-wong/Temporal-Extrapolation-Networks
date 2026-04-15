#!/bin/bash
# 03_quick_test.sh
# 功能: 快速测试模型是否可以运行（1 epoch）
# 用法: bash 03_quick_test.sh <model_name>

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 03_quick_test.sh <model_name>"
    echo "Example: bash 03_quick_test.sh DConv_v11"
    exit 1
fi

MODEL_NAME=$1
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
LOG_FILE="$PROJECT_ROOT/logs/${MODEL_NAME}_quick_test_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$PROJECT_ROOT/logs"

echo "=========================================="
echo "Quick Test (1 epoch)"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Log: $LOG_FILE"
echo ""

# 激活环境
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate tslib

cd "$PROJECT_ROOT"

echo "🚀 Starting quick test..."
echo ""

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96_quick_test \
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
  --train_epochs 1 \
  --itr 1 2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Quick test PASSED"
    echo "{"
    echo "  \"model\": \"$MODEL_NAME\","
    echo "  \"test\": \"quick_test\","
    echo "  \"status\": \"passed\","
    echo "  \"log\": \"$LOG_FILE\""
    echo "}"
else
    echo "❌ Quick test FAILED"
    echo "{"
    echo "  \"model\": \"$MODEL_NAME\","
    echo "  \"test\": \"quick_test\","
    echo "  \"status\": \"failed\","
    echo "  \"exit_code\": $EXIT_CODE,"
    echo "  \"log\": \"$LOG_FILE\""
    echo "}"
fi
echo "=========================================="

exit $EXIT_CODE
