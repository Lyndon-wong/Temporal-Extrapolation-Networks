#!/bin/bash
# 06_check_early_progress.sh
# 功能: 检查前几个 epoch 的表现，判断是否应该早停
# 用法: bash 06_check_early_progress.sh <model_name> [epoch_num]

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 06_check_early_progress.sh <model_name> [epoch_num]"
    echo "Example: bash 06_check_early_progress.sh DConv_v11 3"
    exit 1
fi

MODEL_NAME=$1
CHECK_EPOCH=${2:-3}
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"

echo "=========================================="
echo "Early Progress Checker"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Checking up to Epoch: $CHECK_EPOCH"
echo ""

# 查找最新的日志文件
LOG_FILE=$(ls -t "$PROJECT_ROOT/logs/${MODEL_NAME}_train_"*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "❌ Log file not found for $MODEL_NAME"
    exit 1
fi

echo "📝 Log file: $LOG_FILE"
echo ""

# 提取前 N 个 epoch 的信息
EPOCHS_DATA=$(grep -E "Epoch: [0-9]+, Steps:" "$LOG_FILE" | head -$CHECK_EPOCH)

if [ -z "$EPOCHS_DATA" ]; then
    echo "⚠️  Not enough epoch data yet (need at least $CHECK_EPOCH epochs)"
    exit 0
fi

echo "📊 Epoch Progress:"
echo "----------------------------------------"

# 解析每个 epoch 的数据
declare -a train_losses
declare -a vali_losses

while IFS= read -r line; do
    epoch=$(echo "$line" | grep -oP 'Epoch: \K[0-9]+')
    train_loss=$(echo "$line" | grep -oP 'Train Loss: \K[0-9.]+')
    vali_loss=$(echo "$line" | grep -oP 'Vali Loss: \K[0-9.]+')

    train_losses+=($train_loss)
    vali_losses+=($vali_loss)

    echo "  Epoch $epoch: Train=$train_loss, Vali=$vali_loss"
done <<< "$EPOCHS_DATA"

echo "----------------------------------------"
echo ""

# 判断是否应该早停
SHOULD_STOP=false
STOP_REASON=""

# 检查 1: 训练 loss 是否下降
if [ ${#train_losses[@]} -ge 2 ]; then
    first_train=${train_losses[0]}
    last_train=${train_losses[-1]}

    improvement=$(echo "scale=4; ($first_train - $last_train) / $first_train * 100" | bc)

    if (( $(echo "$improvement < 5" | bc -l) )); then
        SHOULD_STOP=true
        STOP_REASON="Train loss improvement < 5% (${improvement}%)"
    fi
fi

# 检查 2: 验证 loss 是否上升
if [ ${#vali_losses[@]} -ge 2 ]; then
    first_vali=${vali_losses[0]}
    last_vali=${vali_losses[-1]}

    if (( $(echo "$last_vali > $first_vali" | bc -l) )); then
        SHOULD_STOP=true
        STOP_REASON="Validation loss increased (${first_vali} -> ${last_vali})"
    fi
fi

# 检查 3: 是否有 NaN 或错误
if grep -qE "(nan|NaN|inf|Inf)" "$LOG_FILE"; then
    SHOULD_STOP=true
    STOP_REASON="NaN or Inf detected in training"
fi

# 输出判断结果
echo "🔍 Early Stop Decision:"
echo "{"
echo "  \"model\": \"$MODEL_NAME\","
echo "  \"epochs_checked\": $CHECK_EPOCH,"
echo "  \"should_stop\": $SHOULD_STOP,"
echo "  \"reason\": \"$STOP_REASON\","
echo "  \"train_loss_first\": ${train_losses[0]},"
echo "  \"train_loss_last\": ${train_losses[-1]},"
echo "  \"vali_loss_first\": ${vali_losses[0]},"
echo "  \"vali_loss_last\": ${vali_losses[-1]}"
echo "}"
echo ""

if [ "$SHOULD_STOP" = true ]; then
    echo "⚠️  Recommendation: STOP training"
    echo "   Reason: $STOP_REASON"
    echo ""
    echo "   To stop: bash scripts/workflow_tools/07_stop_training.sh $MODEL_NAME"
else
    echo "✅ Recommendation: CONTINUE training"
    echo "   Training is progressing well"
fi

echo "=========================================="
