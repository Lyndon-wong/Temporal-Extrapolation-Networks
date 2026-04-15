#!/bin/bash
# 09_record_iteration.sh
# 功能: 记录一次完整的迭代结果
# 用法: bash 09_record_iteration.sh <model_name> <mse> <mae> <params> <decision>

set -e

if [ $# -lt 5 ]; then
    echo "Usage: bash 09_record_iteration.sh <model_name> <mse> <mae> <params> <decision>"
    echo "Example: bash 09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue"
    exit 1
fi

MODEL_NAME=$1
MSE=$2
MAE=$3
PARAMS=$4
DECISION=$5  # continue, stop, success

PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
RECORD_FILE="$PROJECT_ROOT/iteration_history.jsonl"

TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

# 创建 JSON 记录
RECORD=$(cat <<EOF
{
  "timestamp": "$TIMESTAMP",
  "model": "$MODEL_NAME",
  "results": {
    "mse": $MSE,
    "mae": $MAE
  },
  "params": $PARAMS,
  "decision": "$DECISION",
  "benchmarks": {
    "timexer_mse": 0.1400,
    "v8b_mse": 0.1596
  }
}
EOF
)

# 追加到记录文件
echo "$RECORD" >> "$RECORD_FILE"

echo "=========================================="
echo "Iteration Recorded"
echo "=========================================="
echo "$RECORD" | python3 -m json.tool
echo ""
echo "📝 Record saved to: $RECORD_FILE"
echo "=========================================="
