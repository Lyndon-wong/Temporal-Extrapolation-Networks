#!/bin/bash
# 08_extract_results.sh
# 功能: 提取训练完成后的结果
# 用法: bash 08_extract_results.sh <model_name>

set -e

if [ $# -lt 1 ]; then
    echo "Usage: bash 08_extract_results.sh <model_name>"
    echo "Example: bash 08_extract_results.sh DConv_v11"
    exit 1
fi

MODEL_NAME=$1
PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
RESULT_FILE="$PROJECT_ROOT/result_long_term_forecast.txt"

echo "=========================================="
echo "Results Extractor"
echo "=========================================="
echo "Model: $MODEL_NAME"
echo ""

# 从结果文件中提取
echo "🔍 Searching for results in: $RESULT_FILE"
echo ""

RESULT_LINE=$(grep "ECL_96_96_${MODEL_NAME}" "$RESULT_FILE" | tail -1)

if [ -z "$RESULT_LINE" ]; then
    echo "❌ No results found for $MODEL_NAME on ECL 96->96"
    echo "{"
    echo "  \"model\": \"$MODEL_NAME\","
    echo "  \"status\": \"not_found\""
    echo "}"
    exit 1
fi

# 提取指标
MSE=$(echo "$RESULT_LINE" | grep -oP 'mse:\K[0-9.]+')
MAE=$(echo "$RESULT_LINE" | grep -oP 'mae:\K[0-9.]+')

echo "✅ Results found:"
echo "{"
echo "  \"model\": \"$MODEL_NAME\","
echo "  \"dataset\": \"ECL\","
echo "  \"task\": \"96->96\","
echo "  \"mse\": $MSE,"
echo "  \"mae\": $MAE,"
echo "  \"status\": \"completed\""
echo "}"
echo ""

# 与 benchmark 对比
echo "📊 Comparison with Benchmarks:"
echo "----------------------------------------"

# TimeXer
TIMEXER_MSE=0.1400
TIMEXER_MAE=0.2419

mse_diff=$(echo "scale=4; ($MSE - $TIMEXER_MSE) / $TIMEXER_MSE * 100" | bc)
mae_diff=$(echo "scale=4; ($MAE - $TIMEXER_MAE) / $TIMEXER_MAE * 100" | bc)

echo "vs TimeXer (target):"
echo "  MSE: $MSE vs $TIMEXER_MSE (${mse_diff}%)"
echo "  MAE: $MAE vs $TIMEXER_MAE (${mae_diff}%)"

if (( $(echo "$MSE < $TIMEXER_MSE" | bc -l) )); then
    echo "  ✅ BETTER than TimeXer!"
else
    echo "  ❌ Not better than TimeXer"
fi

echo ""

# DConv_v8b
V8B_MSE=0.1596
V8B_MAE=0.2448

mse_diff_v8b=$(echo "scale=4; ($MSE - $V8B_MSE) / $V8B_MSE * 100" | bc)
mae_diff_v8b=$(echo "scale=4; ($MAE - $V8B_MAE) / $V8B_MAE * 100" | bc)

echo "vs DConv_v8b (baseline):"
echo "  MSE: $MSE vs $V8B_MSE (${mse_diff_v8b}%)"
echo "  MAE: $MAE vs $V8B_MAE (${mae_diff_v8b}%)"

if (( $(echo "$MSE < $V8B_MSE" | bc -l) )); then
    echo "  ✅ BETTER than v8b"
else
    echo "  ❌ Not better than v8b"
fi

echo "----------------------------------------"
echo ""

# 输出 JSON 格式的完整对比
echo "{"
echo "  \"model\": \"$MODEL_NAME\","
echo "  \"results\": {"
echo "    \"mse\": $MSE,"
echo "    \"mae\": $MAE"
echo "  },"
echo "  \"comparison\": {"
echo "    \"vs_timexer\": {"
echo "      \"mse_diff_percent\": $mse_diff,"
echo "      \"mae_diff_percent\": $mae_diff,"
echo "      \"better\": $([ $(echo "$MSE < $TIMEXER_MSE" | bc -l) -eq 1 ] && echo "true" || echo "false")"
echo "    },"
echo "    \"vs_v8b\": {"
echo "      \"mse_diff_percent\": $mse_diff_v8b,"
echo "      \"mae_diff_percent\": $mae_diff_v8b,"
echo "      \"better\": $([ $(echo "$MSE < $V8B_MSE" | bc -l) -eq 1 ] && echo "true" || echo "false")"
echo "    }"
echo "  }"
echo "}"

echo ""
echo "=========================================="
