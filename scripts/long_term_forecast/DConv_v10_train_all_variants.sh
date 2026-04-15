#!/bin/bash

# DConv v10 系列模型顺序训练脚本 - 训练所有三个变体
# 训练顺序: v10a -> v10b -> v10c
# 包含: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Traffic, Exchange

# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate tslib

export CUDA_VISIBLE_DEVICES=0

# 创建日志目录
mkdir -p logs

echo "=========================================="
echo "DConv v10 系列顺序训练"
echo "训练顺序: v10a -> v10b -> v10c"
echo "开始时间: $(date)"
echo "=========================================="

# 训练三个变体
for model_name in DConv_v10a DConv_v10b DConv_v10c; do
  echo ""
  echo "=========================================="
  echo "开始训练模型: $model_name"
  echo "当前时间: $(date)"
  echo "=========================================="

  LOG_FILE="logs/${model_name}_all_datasets_$(date +%Y%m%d_%H%M%S).log"

  # ==================== ETTh1 ====================
  echo "训练 ETTh1 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  ETTh1 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh1.csv \
      --model_id ETTh1_96_${pred_len} \
      --model $model_name \
      --data ETTh1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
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
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== ETTh2 ====================
  echo "训练 ETTh2 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  ETTh2 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTh2.csv \
      --model_id ETTh2_96_${pred_len} \
      --model $model_name \
      --data ETTh2 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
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
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== ETTm1 ====================
  echo "训练 ETTm1 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  ETTm1 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTm1.csv \
      --model_id ETTm1_96_${pred_len} \
      --model $model_name \
      --data ETTm1 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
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
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== ETTm2 ====================
  echo "训练 ETTm2 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  ETTm2 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/ETT-small/ \
      --data_path ETTm2.csv \
      --model_id ETTm2_96_${pred_len} \
      --model $model_name \
      --data ETTm2 \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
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
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== Weather ====================
  echo "训练 Weather 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  Weather 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/weather/ \
      --data_path weather.csv \
      --model_id weather_96_${pred_len} \
      --model $model_name \
      --data custom \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
      --e_layers 6 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 21 \
      --dec_in 21 \
      --c_out 21 \
      --d_model 64 \
      --d_ff 128 \
      --dropout 0.1 \
      --moving_avg 25 \
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== Traffic ====================
  echo "训练 Traffic 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  Traffic 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/traffic/ \
      --data_path traffic.csv \
      --model_id traffic_96_${pred_len} \
      --model $model_name \
      --data custom \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
      --e_layers 6 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 862 \
      --dec_in 862 \
      --c_out 862 \
      --d_model 64 \
      --d_ff 128 \
      --dropout 0.1 \
      --moving_avg 25 \
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  # ==================== Exchange ====================
  echo "训练 Exchange 数据集..." | tee -a $LOG_FILE

  for pred_len in 96 192 336 720; do
    echo "  Exchange 96->$pred_len" | tee -a $LOG_FILE
    python -u run.py \
      --task_name long_term_forecast \
      --is_training 1 \
      --root_path ./dataset/exchange_rate/ \
      --data_path exchange_rate.csv \
      --model_id Exchange_96_${pred_len} \
      --model $model_name \
      --data custom \
      --features M \
      --seq_len 96 \
      --label_len 48 \
      --pred_len $pred_len \
      --e_layers 6 \
      --d_layers 1 \
      --factor 3 \
      --enc_in 8 \
      --dec_in 8 \
      --c_out 8 \
      --d_model 64 \
      --d_ff 128 \
      --dropout 0.1 \
      --moving_avg 25 \
      --des 'Exp' \
      --itr 1 \
      --learning_rate 0.001 \
      --train_epochs 10 2>&1 | tee -a $LOG_FILE
  done

  echo "=========================================="
  echo "$model_name 训练完成"
  echo "完成时间: $(date)"
  echo "=========================================="
done

echo ""
echo "=========================================="
echo "所有模型训练完成！"
echo "结束时间: $(date)"
echo "=========================================="
