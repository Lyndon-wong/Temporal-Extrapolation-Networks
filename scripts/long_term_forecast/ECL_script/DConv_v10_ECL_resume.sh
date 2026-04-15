#!/bin/bash

# Resume ECL training - only train missing experiments
# v10b: only 720 remaining
# v10c: all 4 prediction lengths (with batch_size=8)

# Activate conda environment
source /home/b220/miniconda3/etc/profile.d/conda.sh
conda activate tslib

# Set GPU
export CUDA_VISIBLE_DEVICES=0

# Base configuration
seq_len=96
label_len=48
d_model=64
d_ff=256
e_layers=6
learning_rate=0.001
train_epochs=10

# Checkpoint directory (temporary)
checkpoint_base="/tmp/tslib_checkpoints_ecl"

echo "=========================================="
echo "Resume ECL Training"
echo "=========================================="
echo "Start time: $(date)"
echo ""

# Train v10b 720 (the only missing one)
echo "=========================================="
echo "Training DConv_v10b - ECL 96->720"
echo "=========================================="
pred_len=720
batch_size=16
checkpoint_dir="${checkpoint_base}/DConv_v10b_ECL_${pred_len}"

set +e
python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/electricity/ \
    --data_path electricity.csv \
    --model_id ECL_${seq_len}_${pred_len} \
    --model DConv_v10b \
    --data custom \
    --features M \
    --seq_len ${seq_len} \
    --label_len ${label_len} \
    --pred_len ${pred_len} \
    --e_layers ${e_layers} \
    --d_layers 1 \
    --factor 3 \
    --enc_in 321 \
    --dec_in 321 \
    --c_out 321 \
    --des 'Exp' \
    --d_model ${d_model} \
    --d_ff ${d_ff} \
    --batch_size ${batch_size} \
    --learning_rate ${learning_rate} \
    --train_epochs ${train_epochs} \
    --patience 3 \
    --checkpoints ${checkpoint_dir}/ \
    --itr 1

if [ $? -eq 0 ]; then
    echo "✓ DConv_v10b ECL 96->720 completed"
else
    echo "✗ DConv_v10b ECL 96->720 failed"
fi

echo ""
echo "=========================================="
echo "Training DConv_v10c - All prediction lengths"
echo "=========================================="

# Train all v10c experiments with batch_size=8
batch_size=8
pred_lens=(96 192 336 720)

for pred_len in "${pred_lens[@]}"; do
    echo ""
    echo "DConv_v10c - ECL ${seq_len}->${pred_len}"
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"

    checkpoint_dir="${checkpoint_base}/DConv_v10c_ECL_${pred_len}"

    set +e
    python -u run.py \
        --task_name long_term_forecast \
        --is_training 1 \
        --root_path ./dataset/electricity/ \
        --data_path electricity.csv \
        --model_id ECL_${seq_len}_${pred_len} \
        --model DConv_v10c \
        --data custom \
        --features M \
        --seq_len ${seq_len} \
        --label_len ${label_len} \
        --pred_len ${pred_len} \
        --e_layers ${e_layers} \
        --d_layers 1 \
        --factor 3 \
        --enc_in 321 \
        --dec_in 321 \
        --c_out 321 \
        --des 'Exp' \
        --d_model ${d_model} \
        --d_ff ${d_ff} \
        --batch_size ${batch_size} \
        --learning_rate ${learning_rate} \
        --train_epochs ${train_epochs} \
        --patience 3 \
        --checkpoints ${checkpoint_dir}/ \
        --itr 1

    if [ $? -eq 0 ]; then
        echo "✓ DConv_v10c ECL ${seq_len}->${pred_len} completed"
    else
        echo "✗ DConv_v10c ECL ${seq_len}->${pred_len} failed"
    fi

    echo "----------------------------------------"
done

echo ""
echo "=========================================="
echo "All Training Completed"
echo "=========================================="
echo "End time: $(date)"
echo ""
echo "Results saved in: ./results/"
