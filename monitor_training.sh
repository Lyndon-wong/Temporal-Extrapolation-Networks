#!/bin/bash

# DConv v10c 训练监控脚本

echo "=========================================="
echo "DConv_v10c 训练状态监控"
echo "时间: $(date)"
echo "=========================================="
echo ""

# 1. 检查 screen 会话
echo "📺 Screen 会话状态:"
screen -ls | grep tswin
echo ""

# 2. 检查训练进程
echo "🔄 训练进程状态:"
ps aux | grep "python.*run.py.*DConv_v10c" | grep -v grep | head -3
echo ""

# 3. 检查当前训练的数据集
echo "📊 当前训练任务:"
ps aux | grep "python.*run.py" | grep -v grep | grep -oP "model_id \K[^ ]+" | head -1
echo ""

# 4. 检查最新结果
echo "📈 最新训练结果 (最后5行):"
tail -5 result_long_term_forecast.txt 2>/dev/null || echo "暂无结果文件"
echo ""

# 5. 检查日志文件
echo "📝 日志文件:"
ls -lht logs/ 2>/dev/null | head -3 || echo "暂无日志文件"
echo ""

# 6. 统计已完成的实验数
echo "✅ 已完成实验数:"
grep "DConv_v10c" result_long_term_forecast.txt 2>/dev/null | wc -l
echo ""

echo "=========================================="
echo "提示:"
echo "  - 查看实时输出: screen -r tswin"
echo "  - 退出 screen: Ctrl+A 然后按 D"
echo "  - 停止训练: screen -S tswin -X quit"
echo "=========================================="
