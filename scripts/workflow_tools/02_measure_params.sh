#!/bin/bash
# 02_measure_params.sh
# 功能: 测量模型参数量和效率指标
# 用法: bash 02_measure_params.sh <model_name>

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 02_measure_params.sh <model_name>"
    echo "Example: bash 02_measure_params.sh DConv_v11"
    exit 1
fi

MODEL_NAME=$1
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
OUTPUT_DIR="$PROJECT_ROOT/results/benchmark"
OUTPUT_FILE="$OUTPUT_DIR/${MODEL_NAME}_ECL_96_96.json"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "Model Efficiency Benchmark"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo "Task: ECL 96->96"
echo ""

# 激活环境
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate tslib

cd "$PROJECT_ROOT"

echo "🔍 Measuring parameters and efficiency..."
python analysis/benchmark_model_efficiency.py \
  --task_name long_term_forecast \
  --model "$MODEL_NAME" \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 321 \
  --d_model 64 \
  --e_layers 6 \
  --save_json "$OUTPUT_FILE" 2>&1 | tee /tmp/benchmark_${MODEL_NAME}.log

echo ""
echo "=========================================="
echo "📊 Results saved to: $OUTPUT_FILE"
echo "=========================================="

# 提取并格式化输出关键指标
if [ -f "$OUTPUT_FILE" ]; then
    echo ""
    echo "📈 Key Metrics:"
    cat "$OUTPUT_FILE" | python3 -m json.tool
else
    echo "⚠️  Benchmark file not generated!"
fi

echo ""
echo "✅ Benchmark completed"
