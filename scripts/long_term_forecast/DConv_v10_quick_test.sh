#!/bin/bash

# DConv v10 系列模型快速测试脚本
# 用于验证三个变体模型是否能正常运行

# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate tslib

export CUDA_VISIBLE_DEVICES=0

echo "=========================================="
echo "DConv v10 系列模型快速测试"
echo "=========================================="

# 测试配置: 使用 ETTh1 数据集，只训练 1 个 epoch
test_dataset="ETTh1"
test_epochs=1

for model_name in DConv_v10a DConv_v10b DConv_v10c; do
  echo ""
  echo "测试模型: $model_name"
  echo "----------------------------------------"

  python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTh1.csv \
    --model_id ${test_dataset}_96_96_test \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len 96 \
    --label_len 48 \
    --pred_len 96 \
    --e_layers 6 \
    --d_layers 1 \
    --factor 3 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --d_model 64 \
    --d_ff 128 \
    --dropout 0.1 \
    --moving_avg 25 \
    --des 'Test' \
    --itr 1 \
    --learning_rate 0.001 \
    --train_epochs $test_epochs

  if [ $? -eq 0 ]; then
    echo "✓ $model_name 测试通过"
  else
    echo "✗ $model_name 测试失败"
  fi
done

echo ""
echo "=========================================="
echo "测试完成"
echo "=========================================="
