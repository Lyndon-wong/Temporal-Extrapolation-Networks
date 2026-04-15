# DConv v10 系列模型训练脚本使用说明

本目录包含 DConv v10 系列三个变体模型的训练脚本。

## 模型变体

### DConv_v10a - 自适应多尺度卷积核选择
- **核心创新**: 动态尺度权重，根据输入特征自适应调整多尺度分支权重
- **预期优势**: 更好的跨数据集泛化能力
- **参数增加**: <5%
- **速度影响**: <10%

### DConv_v10b - 深度可分离卷积的通道交互增强
- **核心创新**: Channel Shuffle + 轻量通道注意力 + 跨层通道连接
- **预期优势**: 更好地捕捉多变量时间序列的跨通道依赖
- **参数增加**: <8%
- **速度影响**: <15%

### DConv_v10c - 时序因果感知的渐进卷积
- **核心创新**: 因果Padding + 渐进膨胀策略 + 时序位置编码
- **预期优势**: 更符合时间序列预测的因果性质，更好的长期依赖建模
- **参数增加**: <3%
- **速度影响**: ~0%

## 训练脚本

### 1. 快速测试脚本
```bash
bash scripts/long_term_forecast/DConv_v10_quick_test.sh
```
- 用途: 快速验证三个模型是否能正常运行
- 数据集: ETTh1
- 训练轮数: 1 epoch
- 预测长度: 96

### 2. ECL 数据集单独训练
```bash
# 训练 DConv_v10a
bash scripts/long_term_forecast/ECL_script/DConv_v10a.sh

# 训练 DConv_v10b
bash scripts/long_term_forecast/ECL_script/DConv_v10b.sh

# 训练 DConv_v10c
bash scripts/long_term_forecast/ECL_script/DConv_v10c.sh
```
- 数据集: ECL (Electricity)
- 预测长度: 96, 192, 336, 720
- 训练轮数: 10 epochs

### 3. 多数据集批量训练
```bash
# 训练 DConv_v10a (所有数据集)
bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10a

# 训练 DConv_v10b (所有数据集)
bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10b

# 训练 DConv_v10c (所有数据集)
bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10c
```
- 数据集: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Traffic, Exchange
- 预测长度: 96, 192, 336, 720 (每个数据集)
- 训练轮数: 10 epochs
- 总实验数: 7 datasets × 4 horizons = 28 experiments

## 模型配置

所有三个变体使用相同的基础配置:
- `d_model`: 64
- `e_layers`: 6
- `dropout`: 0.1
- `moving_avg`: 25
- `learning_rate`: 0.001
- `train_epochs`: 10

## GPU 配置

默认使用 GPU 0，可以通过修改脚本中的 `CUDA_VISIBLE_DEVICES` 来指定其他GPU:
```bash
export CUDA_VISIBLE_DEVICES=0  # 使用 GPU 0
export CUDA_VISIBLE_DEVICES=1  # 使用 GPU 1
export CUDA_VISIBLE_DEVICES=0,1  # 使用 GPU 0 和 1
```

## 结果位置

训练完成后，结果会保存在:
- **Checkpoints**: `./checkpoints/<model_id>/checkpoint.pth`
- **预测结果**: `./results/<model_id>/`
- **测试结果**: `./test_results/<model_id>/`
- **汇总结果**: `result_long_term_forecast.txt`

## 推荐训练顺序

1. **快速验证**: 先运行 `DConv_v10_quick_test.sh` 确保模型能正常运行
2. **单数据集测试**: 在 ECL 上测试三个变体，选出最优的一个
3. **全数据集评估**: 对最优变体进行全数据集评估

## 注意事项

1. 确保数据集已下载到正确位置:
   - ETT 系列: `./dataset/ETT-small/`
   - ECL: `./dataset/electricity/`
   - Weather: `./dataset/weather/`
   - Traffic: `./dataset/traffic/`
   - Exchange: `./dataset/exchange_rate/`

2. 训练时间估算:
   - ECL 单个 horizon: ~30-60分钟 (取决于GPU)
   - 全数据集 (28 experiments): ~10-20小时

3. 如需修改训练参数，直接编辑对应的 `.sh` 脚本文件

## 性能基准

参考 DConv_v8b 的性能:
- ECL 96→96: MSE=0.1596, MAE=0.2448
- 参数量: ~465K

v10 系列目标是在保持或略微增加参数量的前提下，提升综合性能和跨数据集泛化能力。
