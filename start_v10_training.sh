#!/bin/bash

# 启动 DConv v10 系列训练的便捷脚本

cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks

echo "=========================================="
echo "启动 DConv v10 系列训练"
echo "=========================================="

# 停止旧的 screen 会话（如果存在）
screen -S tswin -X quit 2>/dev/null

echo "等待旧进程清理..."
sleep 2

# 创建新的 screen 会话
screen -dmS tswin bash -c "bash scripts/long_term_forecast/DConv_v10_train_all_variants_safe.sh"

echo "等待训练启动..."
sleep 3

# 检查状态
echo ""
echo "Screen 会话状态:"
screen -ls

echo ""
echo "训练进程状态:"
ps aux | grep "python.*run.py" | grep -v grep | head -3

echo ""
echo "=========================================="
echo "训练已启动！"
echo "查看实时输出: screen -r tswin"
echo "退出 screen: Ctrl+A 然后按 D"
echo "监控训练: bash monitor_training.sh"
echo "=========================================="
