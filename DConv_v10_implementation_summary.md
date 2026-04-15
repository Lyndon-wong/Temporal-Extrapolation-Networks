# DConv v10 系列模型实现总结

## 完成时间
2026-04-14

## 实现内容

### 1. 三个模型变体

#### DConv_v10a - 自适应多尺度卷积核选择
- **文件**: `models/DConv_v10a.py`
- **核心创新**: 
  - 动态尺度选择器：根据输入特征自适应调整多尺度分支权重
  - 层级尺度演化：浅层偏好小核，深层偏好大核
  - 通道分组尺度：不同通道组使用不同尺度组合
- **技术细节**:
  - 使用 `AdaptiveAvgPool1d + Conv1d + Softmax` 实现动态尺度权重
  - 保持 V8b 的时频交替架构
- **预期效果**:
  - 参数增加: <5%
  - 速度影响: <10%
  - 优势: 更好的跨数据集泛化能力

#### DConv_v10b - 深度可分离卷积的通道交互增强
- **文件**: `models/DConv_v10b.py`
- **核心创新**:
  - Channel Shuffle：促进不同组间信息交换
  - 轻量通道注意力：动态调整通道重要性
  - 跨层通道连接：浅层特征直接参与深层决策
- **技术细节**:
  - `EnhancedDWConv` 模块封装 DWConv + Shuffle + Attention
  - 通道注意力使用 1/4 压缩比
  - 支持跨层特征融合
- **预期效果**:
  - 参数增加: <8%
  - 速度影响: <15%
  - 优势: 更好地捕捉多变量时间序列的跨通道依赖

#### DConv_v10c - 时序因果感知的渐进卷积
- **文件**: `models/DConv_v10c.py`
- **核心创新**:
  - 因果Padding：只在左侧padding，确保时序因果性
  - 渐进膨胀策略：浅层小膨胀率，深层大膨胀率
  - 时序位置编码：显式建模时间步的相对位置关系
- **技术细节**:
  - `CausalDWConv` 实现因果卷积
  - 渐进膨胀尺度：浅层 `[(7,1), (7,2), (7,3)]`，深层 `[(15,5), (15,11), (31,21)]`
  - 可学习的时序位置编码
- **预期效果**:
  - 参数增加: <3%
  - 速度影响: ~0%
  - 优势: 更符合时间序列预测的因果性质，更好的长期依赖建模

### 2. 训练脚本

#### ECL 数据集单独训练
- `scripts/long_term_forecast/ECL_script/DConv_v10a.sh`
- `scripts/long_term_forecast/ECL_script/DConv_v10b.sh`
- `scripts/long_term_forecast/ECL_script/DConv_v10c.sh`
- 覆盖预测长度: 96, 192, 336, 720
- 训练轮数: 10 epochs

#### 多数据集批量训练
- `scripts/long_term_forecast/DConv_v10_all_datasets.sh`
- 支持的数据集: ETTh1, ETTh2, ETTm1, ETTm2, Weather, Traffic, Exchange
- 每个数据集 4 个预测长度
- 总实验数: 7 × 4 = 28 experiments
- 使用方法: `bash DConv_v10_all_datasets.sh [DConv_v10a|DConv_v10b|DConv_v10c]`

#### 快速测试脚本
- `scripts/long_term_forecast/DConv_v10_quick_test.sh`
- 用途: 快速验证三个模型是否能正常运行
- 测试数据集: ETTh1
- 训练轮数: 1 epoch

#### 使用说明文档
- `scripts/long_term_forecast/DConv_v10_README.md`

### 3. 环境配置

所有脚本已配置：
- Conda 环境: `tslib`
- 自动激活命令:
  ```bash
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate tslib
  ```
- 默认 GPU: `CUDA_VISIBLE_DEVICES=0`

### 4. 模型配置

统一配置参数:
```bash
--d_model 64
--e_layers 6
--dropout 0.1
--moving_avg 25
--learning_rate 0.001
--train_epochs 10
```

## 使用流程

### 推荐训练顺序

1. **快速验证**（必须）
   ```bash
   bash scripts/long_term_forecast/DConv_v10_quick_test.sh
   ```
   确保三个模型都能正常运行

2. **ECL 单数据集测试**（推荐）
   ```bash
   bash scripts/long_term_forecast/ECL_script/DConv_v10a.sh
   bash scripts/long_term_forecast/ECL_script/DConv_v10b.sh
   bash scripts/long_term_forecast/ECL_script/DConv_v10c.sh
   ```
   在 ECL 上对比三个变体，选出最优的

3. **全数据集评估**（可选）
   ```bash
   bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10a
   bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10b
   bash scripts/long_term_forecast/DConv_v10_all_datasets.sh DConv_v10c
   ```
   对最优变体或所有变体进行全面评估

## 性能基准

### 参考基线 (DConv_v8b)
- ECL 96→96: MSE=0.1596, MAE=0.2448
- 参数量: ~465K

### 预期目标
- **v10a**: 跨数据集泛化能力提升，参数 ~485K
- **v10b**: 多变量建模能力提升，参数 ~500K
- **v10c**: 因果性和长期依赖建模提升，参数 ~480K

## 结果位置

训练完成后，结果保存在:
- Checkpoints: `./checkpoints/<model_id>/checkpoint.pth`
- 预测结果: `./results/<model_id>/`
- 测试结果: `./test_results/<model_id>/`
- 汇总结果: `result_long_term_forecast.txt`

## 设计原则

所有三个变体严格遵循:
1. **以卷积为核心**: 没有引入 Transformer 或其他非卷积结构
2. **继承成功设计**: 保留 V8b 的 CI主干、序列分解、时频交替、逐通道融合
3. **针对性改进**: 每个变体针对不同的潜在瓶颈
4. **效率可控**: 参数和速度开销控制在合理范围内

## 三个变体的选择建议

- **v10c (因果渐进卷积)**: 推荐优先尝试
  - 实现最简单
  - 理论基础最扎实（时序因果性）
  - 速度影响最小
  - 适合所有时间序列预测任务

- **v10a (自适应尺度)**: 次优选择
  - 与 V8b 的多尺度理念一脉相承
  - 对不同数据集的自适应性强
  - 适合需要跨数据集泛化的场景

- **v10b (通道交互)**: 特定场景
  - 对多变量数据集可能有显著提升
  - 适合通道间依赖强的数据（如 Traffic, ECL）
  - 需要权衡效率开销

## 后续工作

1. 运行快速测试验证模型可用性
2. 在 ECL 上对比三个变体性能
3. 选出最优变体进行全数据集评估
4. 根据实验结果撰写版本文档
5. 如果超越 V8b，更新 benchmark

## 注意事项

1. 确保数据集已下载到正确位置
2. 训练时间估算: ECL 单个 horizon ~30-60分钟，全数据集 ~10-20小时
3. 所有脚本已设置为可执行权限
4. 如需修改 GPU，编辑脚本中的 `CUDA_VISIBLE_DEVICES`
5. 如需修改训练参数，直接编辑对应的 `.sh` 文件
