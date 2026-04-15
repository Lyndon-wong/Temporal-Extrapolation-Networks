#!/bin/bash

# DConv v10b and v10c Training on ECL Dataset
# Purpose: Compare v10b/v10c with historical best v8b (MSE=0.1596 on ECL 96->96)
# Date: 2026-04-14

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
batch_size_v10b=16  # v10b can handle batch_size 16
batch_size_v10c=8   # v10c needs smaller batch_size due to higher memory usage
learning_rate=0.001
train_epochs=10

# Checkpoint directory (temporary)
checkpoint_base="/tmp/tslib_checkpoints_ecl"

# Prediction lengths to test
pred_lens=(96 192 336 720)

# Models to train
models=("DConv_v10b" "DConv_v10c")

echo "=========================================="
echo "DConv v10b/v10c Training on ECL Dataset"
echo "=========================================="
echo "Start time: $(date)"
echo "Models: ${models[@]}"
echo "Prediction lengths: ${pred_lens[@]}"
echo "Total experiments: $((${#models[@]} * ${#pred_lens[@]}))"
echo ""

# Counter for progress tracking
total_experiments=$((${#models[@]} * ${#pred_lens[@]}))
current_experiment=0

# Train each model variant
for model_name in "${models[@]}"; do
    echo ""
    echo "=========================================="
    echo "Training ${model_name}"
    echo "=========================================="

    for pred_len in "${pred_lens[@]}"; do
        current_experiment=$((current_experiment + 1))

        echo ""
        echo "[$current_experiment/$total_experiments] ${model_name} - ECL ${seq_len}->${pred_len}"
        echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"

        # Set checkpoint directory for this experiment
        checkpoint_dir="${checkpoint_base}/${model_name}_ECL_${pred_len}"

        # Set batch_size based on model variant
        if [[ ${model_name} == "DConv_v10c" ]]; then
            current_batch_size=${batch_size_v10c}
        else
            current_batch_size=${batch_size_v10b}
        fi

        # Enable error handling for this command only
        set +e

        python -u run.py \
            --task_name long_term_forecast \
            --is_training 1 \
            --root_path ./dataset/electricity/ \
            --data_path electricity.csv \
            --model_id ECL_${seq_len}_${pred_len} \
            --model ${model_name} \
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
            --batch_size ${current_batch_size} \
            --learning_rate ${learning_rate} \
            --train_epochs ${train_epochs} \
            --patience 3 \
            --checkpoints ${checkpoint_dir}/ \
            --itr 1

        exit_code=$?
        set -e

        if [ $exit_code -eq 0 ]; then
            echo "✓ ${model_name} ECL ${seq_len}->${pred_len} completed successfully"
        else
            echo "✗ ${model_name} ECL ${seq_len}->${pred_len} failed with exit code $exit_code"
        fi

        echo "----------------------------------------"
    done
done

echo ""
echo "=========================================="
echo "All Training Completed"
echo "=========================================="
echo "End time: $(date)"
echo ""
echo "Results saved in: ./results/"
echo "Checkpoints saved in: ${checkpoint_base}/ (temporary)"
echo ""
echo "To compare with v8b baseline:"
echo "  v8b best: ECL 96->96 MSE=0.1596"
echo "  Check: results/long_term_forecast_ECL_96_96_DConv_v10b*/metrics.npy"
echo "  Check: results/long_term_forecast_ECL_96_96_DConv_v10c*/metrics.npy"
