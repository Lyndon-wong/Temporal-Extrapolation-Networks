#!/bin/bash
# 05_monitor_training.sh
# 功能: 监控训练进度并输出关键指标
# 用法: bash 05_monitor_training.sh <model_name>

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 05_monitor_training.sh <model_name>"
    echo "Example: bash 05_monitor_training.sh DConv_v11"
    exit 1
fi

MODEL_NAME=$1
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
PID_FILE="/tmp/training_${MODEL_NAME}.pid"

echo "=========================================="
echo "Training Monitor"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo ""

# 检查 PID 文件
if [ ! -f "$PID_FILE" ]; then
    echo "❌ PID file not found: $PID_FILE"
    echo "Training may not be running or was started manually."
    exit 1
fi

TRAIN_PID=$(cat "$PID_FILE")

# 检查进程是否运行
if ! ps -p $TRAIN_PID > /dev/null 2>&1; then
    echo "❌ Training process (PID: $TRAIN_PID) is not running"
    echo "{"
    echo "  \"model\": \"$MODEL_NAME\","
    echo "  \"status\": \"stopped\","
    echo "  \"pid\": $TRAIN_PID"
    echo "}"
    exit 1
fi

# 获取进程运行时间
ELAPSED=$(ps -p $TRAIN_PID -o etime= | tr -d ' ')

echo "✅ Training is running"
echo "{"
echo "  \"model\": \"$MODEL_NAME\","
echo "  \"status\": \"running\","
echo "  \"pid\": $TRAIN_PID,"
echo "  \"elapsed_time\": \"$ELAPSED\""
echo "}"
echo ""

# 查找最新的日志文件
LOG_FILE=$(ls -t "$PROJECT_ROOT/logs/${MODEL_NAME}_train_"*.log 2>/dev/null | head -1)

if [ -z "$LOG_FILE" ]; then
    echo "⚠️  Log file not found"
    exit 0
fi

echo "📝 Log file: $LOG_FILE"
echo ""

# 提取训练进度
echo "📊 Training Progress:"
echo "----------------------------------------"

# 提取最近的 epoch 信息
RECENT_EPOCHS=$(grep -E "Epoch: [0-9]+, Steps:" "$LOG_FILE" | tail -5)

if [ -n "$RECENT_EPOCHS" ]; then
    echo "$RECENT_EPOCHS" | while read line; do
        epoch=$(echo "$line" | grep -oP 'Epoch: \K[0-9]+')
        train_loss=$(echo "$line" | grep -oP 'Train Loss: \K[0-9.]+')
        vali_loss=$(echo "$line" | grep -oP 'Vali Loss: \K[0-9.]+')
        test_loss=$(echo "$line" | grep -oP 'Test Loss: \K[0-9.]+')

        echo "  Epoch $epoch: Train=$train_loss, Vali=$vali_loss, Test=$test_loss"
    done
else
    echo "  No epoch information found yet..."
fi

echo "----------------------------------------"
echo ""

# 检查是否有 early stopping
if grep -q "Early stopping" "$LOG_FILE"; then
    echo "⚠️  Early stopping detected"
fi

# 检查是否有错误
if grep -qE "(Error|Exception|CUDA out of memory)" "$LOG_FILE"; then
    echo "❌ Errors detected in log:"
    grep -E "(Error|Exception|CUDA out of memory)" "$LOG_FILE" | tail -3
fi

echo ""
echo "=========================================="
echo "💡 Commands:"
echo "   View live log: tail -f $LOG_FILE"
echo "   Stop training: kill $TRAIN_PID"
echo "=========================================="
