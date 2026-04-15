#!/bin/bash
# 07_stop_training.sh
# 功能: 停止训练进程
# 用法: bash 07_stop_training.sh <model_name>

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 07_stop_training.sh <model_name>"
    echo "Example: bash 07_stop_training.sh DConv_v11"
    exit 1
fi

MODEL_NAME=$1
PID_FILE="/tmp/training_${MODEL_NAME}.pid"

echo "=========================================="
echo "Training Stopper"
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
    echo "⚠️  Training process (PID: $TRAIN_PID) is not running"
    rm -f "$PID_FILE"
    exit 0
fi

echo "🛑 Stopping training process (PID: $TRAIN_PID)..."

# 发送 SIGTERM 信号
kill $TRAIN_PID

# 等待进程结束
sleep 2

# 检查是否成功停止
if ps -p $TRAIN_PID > /dev/null 2>&1; then
    echo "⚠️  Process still running, sending SIGKILL..."
    kill -9 $TRAIN_PID
    sleep 1
fi

# 清理 PID 文件
rm -f "$PID_FILE"

echo "✅ Training stopped"
echo "{"
echo "  \"model\": \"$MODEL_NAME\","
echo "  \"status\": \"stopped\","
echo "  \"pid\": $TRAIN_PID,"
echo "  \"stopped_at\": \"$(date '+%Y-%m-%d %H:%M:%S')\""
echo "}"
echo "=========================================="
