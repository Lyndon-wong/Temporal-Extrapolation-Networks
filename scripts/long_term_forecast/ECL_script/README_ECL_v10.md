# DConv v10b/v10c ECL Dataset Training

## 目的

在 ECL 数据集上训练 v10b 和 v10c，与历史最优 DConv_v8b (MSE=0.1596) 进行直接对比。

## 训练配置

- **数据集**: ECL (Electricity)
- **模型**: DConv_v10b, DConv_v10c
- **预测长度**: 96, 192, 336, 720
- **总实验数**: 8 (2 models × 4 pred_lens)
- **预计时间**: ~30 分钟

## 基准对比

**历史最优 (DConv_v8b)**:
- ECL 96→96: MSE=0.1596, MAE=0.2548

## 使用方法

### 方式 1: 使用启动脚本（推荐）

```bash
cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks
./start_ecl_training.sh
```

### 方式 2: 直接运行

```bash
cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks
bash scripts/long_term_forecast/ECL_script/DConv_v10b_v10c_ECL.sh
```

### 方式 3: 在 screen 中手动运行

```bash
screen -S ecl_train
cd /home/b220/share/user/wld/project/Temporal-Extrapolation-Networks
bash scripts/long_term_forecast/ECL_script/DConv_v10b_v10c_ECL.sh
# Ctrl+A, D to detach
```

## 监控进度

```bash
# 查看最新结果
ls -lt results/ | grep "ECL.*v10" | head

# 检查训练进程
ps aux | grep "run.py.*DConv_v10" | grep -v grep

# 查看 GPU 使用
nvidia-smi

# 重新连接 screen
screen -r tswin  # 或 screen -r ecl_train
```

## 结果分析

训练完成后，运行以下命令对比结果：

```bash
python3 << 'EOF'
import numpy as np
import os

results_dir = "results"

# v8b baseline
v8b_baseline = {"ECL_96": 0.1596}

print("=" * 70)
print("DConv v10b/v10c vs v8b on ECL Dataset")
print("=" * 70)

for pred_len in [96, 192, 336, 720]:
    print(f"\nECL 96->{pred_len}:")
    
    if pred_len == 96:
        print(f"  v8b (baseline): MSE = {v8b_baseline['ECL_96']:.4f}")
    
    for variant in ["v10b", "v10c"]:
        pattern = f"long_term_forecast_ECL_96_{pred_len}_DConv_{variant}"
        matching = [d for d in os.listdir(results_dir) if d.startswith(pattern)]
        
        for dirname in matching:
            metrics_path = os.path.join(results_dir, dirname, "metrics.npy")
            if os.path.exists(metrics_path):
                metrics = np.load(metrics_path)
                mse = metrics[0]
                
                if pred_len == 96:
                    improvement = (v8b_baseline['ECL_96'] - mse) / v8b_baseline['ECL_96'] * 100
                    status = "✓" if mse < v8b_baseline['ECL_96'] else "✗"
                    print(f"  {variant}: MSE = {mse:.4f} ({status} {improvement:+.1f}%)")
                else:
                    print(f"  {variant}: MSE = {mse:.4f}")

print("\n" + "=" * 70)
EOF
```

## 文件说明

- `DConv_v10b_v10c_ECL.sh`: 主训练脚本
- `start_ecl_training.sh`: 快速启动脚本（自动创建 screen 会话）
- 结果保存在: `./results/long_term_forecast_ECL_96_*_DConv_v10*/`
- 权重保存在: `/tmp/tslib_checkpoints_ecl/` (临时目录)

## 注意事项

1. 确保当前没有其他训练任务占用 GPU
2. ECL 数据集较大 (321 个通道)，训练时间较长
3. 权重保存在 /tmp 目录，重启后会丢失（探索性训练）
