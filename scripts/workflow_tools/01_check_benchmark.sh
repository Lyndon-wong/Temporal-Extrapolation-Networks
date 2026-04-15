#!/bin/bash
# 01_check_benchmark.sh
# 功能: 检查并输出当前 benchmark 基准
# 用法: bash 01_check_benchmark.sh

set -e

PROJECT_ROOT="/home/b220/share/user/wld/project/Temporal-Extrapolation-Networks"
RESULT_FILE="$PROJECT_ROOT/result_long_term_forecast.txt"

echo "=========================================="
echo "Benchmark Checker"
echo "=========================================="
echo ""

# 提取 TimeXer ECL 96->96 结果
echo "📊 Target Benchmark (TimeXer on ECL 96->96):"
timexer_result=$(grep "long_term_forecast_ECL_96_96_TimeXer" "$RESULT_FILE" | tail -1)
if [ -n "$timexer_result" ]; then
    mse=$(echo "$timexer_result" | grep -oP 'mse:\K[0-9.]+')
    mae=$(echo "$timexer_result" | grep -oP 'mae:\K[0-9.]+')

    echo "{"
    echo "  \"model\": \"TimeXer\","
    echo "  \"dataset\": \"ECL\","
    echo "  \"task\": \"96->96\","
    echo "  \"mse\": $mse,"
    echo "  \"mae\": $mae,"
    echo "  \"status\": \"target\""
    echo "}"
else
    echo "⚠️  TimeXer result not found!"
fi

echo ""
echo "📊 Current Best (DConv_v8b on ECL 96->96):"
v8b_result=$(grep "long_term_forecast_ECL_96_96.*v8b" "$RESULT_FILE" | tail -1)
if [ -n "$v8b_result" ]; then
    mse=$(echo "$v8b_result" | grep -oP 'mse:\K[0-9.]+')
    mae=$(echo "$v8b_result" | grep -oP 'mae:\K[0-9.]+')

    echo "{"
    echo "  \"model\": \"DConv_v8b\","
    echo "  \"dataset\": \"ECL\","
    echo "  \"task\": \"96->96\","
    echo "  \"mse\": $mse,"
    echo "  \"mae\": $mae,"
    echo "  \"status\": \"baseline\""
    echo "}"
else
    echo "⚠️  DConv_v8b result not found!"
fi

echo ""
echo "=========================================="
echo "✅ Benchmark check completed"
echo "=========================================="
