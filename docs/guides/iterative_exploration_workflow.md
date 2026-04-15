# 迭代式探索实验工作流

## 目标

在 **ECL 96→96** 任务上超越 **TimeXer**，同时控制参数量小于 TimeXer。

## Benchmark 目标

| 模型 | MSE | MAE | 参数量 |
|------|-----|-----|--------|
| **TimeXer (目标)** | **0.1400** | **0.2419** | ~待测量 |
| DConv_v8b (当前最优) | 0.1596 | 0.2448 | ~465K |
| DConv_v10b (最新) | 0.1634 | 0.2512 | ~待测量 |

**成功标准**: MSE < 0.1400 且参数量 ≤ TimeXer

---

## 核心理念

### 🚀 快速迭代，高效筛选

**核心思想**：
- 在**小任务**上快速试错（ECL 96→96，单个 horizon）
- **多次尝试**，快速筛选出真正有效的设计
- **早停机制**，及时放弃没有潜力的方向
- **GPU 持续利用**，训练和设计并行进行

### ⚡ 效率优先原则

1. **训练不等人** - 一个模型开始训练后，立即设计下一版
2. **早期判断** - 通过前几个 epoch 的 loss 曲线判断潜力
3. **及时止损** - 发现问题立即停止，不浪费 GPU 时间
4. **流水线作业** - 保持 GPU 队列始终有任务

### 🎯 小任务快速验证

**为什么选择 ECL 96→96？**
- 数据集适中（321 通道，训练时间 ~1-2 小时）
- 是主要 benchmark 指标
- 快速反馈，适合迭代

**验证策略**：
- ✅ 先在 ECL 96→96 上验证有效性
- ✅ 确认有效后，再扩展到其他 horizon 和数据集
- ❌ 不要一开始就跑全部数据集（浪费时间）

---

## 核心循环（并行模式）

```
┌─────────────────────────────────────────────────────┐
│  训练 v11 (GPU)  │  设计 v12 (CPU)  │  分析 v10    │
│  ↓ 监控 loss     │  ↓ 写代码        │  ↓ 写文档    │
│  ↓ 早停判断      │  ↓ 准备脚本      │  ↓ 提出假设  │
│  ↓ 完成/停止     │  ↓ 立即启动      │              │
└─────────────────────────────────────────────────────┘
```

**关键点**：
- 训练、设计、分析**并行进行**
- GPU 永远不闲置
- 每个循环只验证**一个核心假设**

---

## Phase 0: 冻结 Benchmark

### 🔧 使用脚本自动化

```bash
# 检查当前 benchmark 基准
bash scripts/workflow_tools/01_check_benchmark.sh
```

**输出示例**：
```json
{
  "model": "TimeXer",
  "dataset": "ECL",
  "task": "96->96",
  "mse": 0.1400,
  "mae": 0.2419,
  "status": "target"
}
{
  "model": "DConv_v8b",
  "dataset": "ECL",
  "task": "96->96",
  "mse": 0.1596,
  "mae": 0.2448,
  "status": "baseline"
}
```

### 0.1 明确对比基准

```yaml
任务: long_term_forecast
数据集: ECL (electricity)
输入长度: 96
预测长度: 96
通道数: 321

主指标: MSE (越低越好)
辅助指标: MAE
效率指标: 参数量、推理速度

当前 Benchmark:
  - TimeXer: MSE=0.1400, MAE=0.2419
  - DConv_v8b: MSE=0.1596, MAE=0.2448 (~465K params)
  
目标: MSE < 0.1400 且 params ≤ TimeXer
```

---

## Phase 1: 反思问题

### 1.1 分析当前最优模型的瓶颈

**必须回答的问题**：

1. **为什么当前模型不如 TimeXer？**
   - 读取最新版本文档: `docs/model/DConv/DConv_v10b.md` (如果存在)
   - 或读取: `docs/research/experiment-reports/DConv/DConv_v8b_report.md`
   - 分析架构差异、设计理念差异

2. **TimeXer 的核心优势是什么？**
   - 读取 TimeXer 模型代码: `models/TimeXer.py`
   - 识别关键模块和设计模式
   - 对比与 DConv 系列的差异

3. **ECL 数据集的特点是什么？**
   - 321 个通道（电力负载数据）
   - 多变量时间序列
   - 可能存在强周期性和跨通道依赖

### 1.2 提出改进假设

**假设必须满足**：
- ✅ 针对性：直接针对识别出的瓶颈
- ✅ 可验证：能通过实验明确验证
- ✅ 单一性：一次只验证一个核心假设
- ✅ 可控性：参数量增长可控

**假设示例**：
```
假设: DConv_v8b 的时频交替机制在 ECL 的多通道场景下不够充分，
      引入更强的跨通道建模能力可以提升性能。

预期改进: MSE 从 0.1596 降低到 0.15 以下
参数增长: <10%
```

### 1.3 创建版本文档

```bash
# 创建新版本文档
docs/model/DConv/DConv_v11.md
```

**必须包含的章节**：
```markdown
# DConv v11

## Motivation
- 基线版本: DConv_v8b (MSE=0.1596)
- 目标: 超越 TimeXer (MSE=0.1400)
- 核心假设: [具体假设]
- 预期改进: [具体指标]

## Architecture Changes
[详细描述改动]

## Implementation
- 模型文件: models/DConv_v11.py
- 训练脚本: scripts/long_term_forecast/ECL_script/DConv_v11.sh
- 新增参数: [如果有]

## Success Criteria
- MSE < 0.1400
- 参数量 ≤ TimeXer
- 训练稳定性良好
```

---

## Phase 2: 改进模型

### 🔴 DConv 核心设计约束（必须遵守）

**DConv 的本质是卷积网络，不是注意力网络！**

#### 核心原则

1. **参数量主要来自卷积层**
   - ✅ 卷积层参数占比 > 80%
   - ❌ 不要让注意力/MLP 成为主要参数来源
   - 📊 每次必须测量并验证卷积层参数占比

2. **以卷积层的组合为核心**
   - ✅ 时域卷积 + 频域卷积的交替
   - ✅ 不同尺度的卷积组合（多尺度卷积）
   - ✅ 因果卷积、扩张卷积、深度可分离卷积等卷积变体
   - ✅ 卷积核大小、步长、扩张率的组合
   - ❌ 不要用大量注意力层替代卷积

3. **轻量辅助模块**
   - ✅ 可以添加轻量的注意力/归一化/门控
   - ✅ 这些模块只是辅助，参数量 < 20%
   - ✅ 辅助模块用于增强卷积特征，而非替代卷积
   - ❌ 不要让辅助模块喧宾夺主

4. **效率优先**
   - ✅ 卷积的计算效率是核心优势
   - ✅ 保持推理速度快于 Transformer 类模型
   - ❌ 不要为了性能牺牲效率

#### 优先探索的方向（符合 DConv 理念）

**卷积层改进**（优先级最高）：
- 多尺度卷积核组合
- 扩张卷积的扩张率调整
- 深度可分离卷积
- 因果卷积的改进
- 时域和频域卷积的比例调整
- 卷积层数和通道数的优化

**卷积组合方式**（优先级高）：
- 时频交替的模式优化
- 残差连接的改进
- 多路径卷积融合
- 层级卷积结构

**轻量辅助机制**（优先级中）：
- 轻量门控机制（参数量小）
- 通道注意力（仅用于特征加权）
- 轻量归一化策略
- 特征融合方式

**不推荐的方向**（违背 DConv 理念）：
- ❌ 大规模自注意力机制
- ❌ 复杂的 Transformer 模块
- ❌ 参数量大的 MLP
- ❌ 任何让卷积层参数占比 < 80% 的设计

### 2.1 实现新模型

**代码位置**：
```
models/DConv_v11.py  # 或其他版本号
```

**实现要求**：
1. 继承或参考现有最优版本
2. 只实现本轮核心假设对应的改动
3. **改动必须符合 DConv 的卷积核心思想**
4. 保持代码清晰，添加必要注释
5. 在文件顶部用注释说明设计意图
6. **明确说明卷积层的改进点**

**模板结构**：
```python
"""
DConv v11 - [核心改进点简述]

Motivation:
- 基于 DConv_v8b
- 针对 ECL 多通道场景的 [具体问题]
- 引入 [具体机制]

Key Changes:
1. [改动1]
2. [改动2]

Expected Improvement:
- MSE: 0.1596 -> <0.15
- Params: ~465K -> ~500K
"""

class Model(nn.Module):
    def __init__(self, configs):
        # 实现
```

### 2.2 注册新参数（如需要）

如果引入新的超参数，在 `run.py` 中添加：

```python
# 在 run.py 的 argparse 部分添加
parser.add_argument('--new_param', type=int, default=64, 
                    help='Description of new parameter')
```

### 2.3 创建训练脚本

```bash
# 复制并修改现有脚本
cp scripts/long_term_forecast/ECL_script/DConv_v10b.sh \
   scripts/long_term_forecast/ECL_script/DConv_v11.sh
```

**脚本配置**：
```bash
model_name="DConv_v11"
seq_len=96
pred_len=96
d_model=64  # 根据设计调整
e_layers=6
train_epochs=10
batch_size=16
learning_rate=0.001
```

### 2.2 测量参数量

**🔧 使用脚本自动化**：

```bash
# 测量模型参数量和效率
bash scripts/workflow_tools/02_measure_params.sh DConv_v11
```

**输出示例**：
```json
{
  "model": "DConv_v11",
  "total_params": 465000,
  "conv_params": 380000,
  "conv_ratio": 0.817,
  "latency_ms": 12.5,
  "memory_mb": 256
}
```

**检查点**：
- ✅ 总参数量 ≤ TimeXer
- ✅ 卷积层参数占比 > 80%
- ✅ 推理速度合理

### 2.3 快速验证可运行性

**🔧 使用脚本自动化**：

```bash
# 快速测试模型（1 epoch）
bash scripts/workflow_tools/03_quick_test.sh DConv_v11
```

**输出示例**：
```json
{
  "model": "DConv_v11",
  "test": "quick_test",
  "status": "passed",
  "log": "logs/DConv_v11_quick_test_20260415_080000.log"
}
```

**检查点**：
- ✅ 模型成功实例化
- ✅ 前向传播无错误
- ✅ 至少能完成 1 个 epoch
- ✅ 无明显的内存泄漏或 OOM

如果失败，回到 Phase 2.1 修复问题。

---

## Phase 3: 训练模型（并行设计下一版）

### 3.1 启动训练（后台运行）

**🔧 使用脚本自动化**：

```bash
# 启动后台训练（10 epochs）
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10
```

**输出示例**：
```json
{
  "model": "DConv_v11",
  "status": "running",
  "pid": 12345,
  "epochs": 10,
  "log_file": "logs/DConv_v11_train_20260415_080000.log",
  "pid_file": "/tmp/training_DConv_v11.pid",
  "start_time": "2026-04-15 08:00:00"
}
```

### 3.2 监控训练进度

**🔧 使用脚本自动化**：

```bash
# 监控训练状态
bash scripts/workflow_tools/05_monitor_training.sh DConv_v11
```

**输出示例**：
```json
{
  "model": "DConv_v11",
  "status": "running",
  "pid": 12345,
  "elapsed_time": "00:15:30"
}

📊 Training Progress:
  Epoch 1: Train=0.2500, Vali=0.1800, Test=0.1750
  Epoch 2: Train=0.2200, Vali=0.1650, Test=0.1620
  Epoch 3: Train=0.2000, Vali=0.1580, Test=0.1550
```

### 3.3 早期判断（Epoch 1-3）

**🔧 使用脚本自动化**：

```bash
# 检查前 3 个 epoch 的表现
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3
```

**输出示例**：
```json
{
  "model": "DConv_v11",
  "epochs_checked": 3,
  "should_stop": false,
  "reason": "",
  "train_loss_first": 0.2500,
  "train_loss_last": 0.2000,
  "vali_loss_first": 0.1800,
  "vali_loss_last": 0.1580
}

✅ Recommendation: CONTINUE training
   Training is progressing well
```

**早停判断标准**：
- ❌ Train loss 改善 < 5%
- ❌ Validation loss 上升
- ❌ 出现 NaN 或 Inf

**如果需要早停**：
```bash
# 停止训练
bash scripts/workflow_tools/07_stop_training.sh DConv_v11
```

### 3.4 并行设计下一版（训练期间）

**在训练运行时，立即开始设计下一版本**：

1. **分析当前版本的设计** (5 分钟)
   - 读取 `docs/model/DConv/DConv_v11.md`
   - 理解核心改进点

2. **提出下一版本假设** (10 分钟)
   - 基于 v11 的设计思路
   - 提出进一步优化方向
   - 遵守 DConv 核心约束

3. **编写下一版本代码** (30-60 分钟)
   - 实现 `models/DConv_v12.py`
   - 创建文档 `docs/model/DConv/DConv_v12.md`
   - 准备训练脚本

**目标**：v11 训练完成时，v12 已经准备好启动！

**或者直接执行命令**：
```bash
nohup python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96 \
  --model DConv_v11 \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 6 \
  --d_layers 1 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --d_model 64 \
  --d_ff 256 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --train_epochs 10 \
  --patience 3 \
  --itr 1 \
  > logs/DConv_v11_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

### 3.2 实时监控训练（关键！）

**训练启动后，立即开始监控前几个 epoch 的表现**

#### 监控脚本
```bash
# 实时查看训练日志
tail -f logs/DConv_v11_*.log

# 或者监控 loss 变化
tail -f logs/DConv_v11_*.log | grep -E "(epoch|loss|Vali Loss)"
```

#### 早期判断标准（前 3 epochs）

**🚨 立即停止的信号**：
- ❌ Epoch 1 训练 loss 不下降或上升
- ❌ Epoch 2 验证 loss 比 epoch 1 更差
- ❌ 出现 NaN 或 Inf
- ❌ GPU OOM 或内存泄漏
- ❌ 训练速度异常慢（比预期慢 2 倍以上）

**⚠️ 需要警惕的信号**：
- ⚠️ Epoch 1-3 验证 loss 下降缓慢（< 5%）
- ⚠️ 训练 loss 和验证 loss 差距过大（过拟合迹象）
- ⚠️ Loss 震荡剧烈

**✅ 有潜力的信号**：
- ✅ Epoch 1-3 验证 loss 稳定下降（> 10%）
- ✅ 训练 loss 和验证 loss 趋势一致
- ✅ Loss 曲线平滑

#### 早停决策

```bash
# 如果发现问题，立即停止训练
kill $(cat /tmp/training_v11.pid)

# 记录停止原因到版本文档
echo "Early stopped at epoch X due to [reason]" >> docs/model/DConv/DConv_v11.md
```

**早停判断时机**：
- **Epoch 1 结束后**：检查是否有致命问题
- **Epoch 3 结束后**：判断是否有潜力继续
- **Epoch 5 结束后**：如果仍无改善，考虑停止

**时间成本考虑**：
- ECL 单个 epoch ~10-15 分钟
- 3 epochs ~30-45 分钟可以判断方向
- 不要等到 10 epochs 全部跑完才发现问题

### 3.3 并行设计下一版（关键！）

**🔥 训练启动后，不要等待，立即开始设计下一版！**

#### 并行工作流

```
时间轴：
00:00 - 启动 v11 训练
00:05 - 监控 v11 epoch 1，同时开始分析 v10 结果
00:15 - v11 epoch 1 完成，判断是否继续
00:20 - 如果 v11 有潜力，开始设计 v12
00:30 - v11 epoch 3 完成，再次判断
00:35 - 完成 v12 代码和脚本
00:40 - v11 继续训练，v12 准备就绪
01:30 - v11 训练完成，立即启动 v12
```

#### 并行任务清单

**在 v11 训练期间完成**：

1. **分析 v10 结果**（15 分钟）
   - 提取性能指标
   - 分析失败原因
   - 更新 v10 文档

2. **设计 v12 假设**（10 分钟）
   - 基于 v10/v11 的经验
   - 提出新的改进方向
   - 创建 v12 文档框架

3. **实现 v12 代码**（20-30 分钟）
   - 编写 `models/DConv_v12.py`
   - 准备训练脚本
   - 快速验证可运行性

4. **准备 v13 备选方案**（10 分钟）
   - 如果 v11/v12 都失败，v13 怎么办？
   - 准备 2-3 个备选假设

**目标**：v11 训练完成时，v12 已经准备好立即启动

### 3.4 GPU 队列管理

**保持 GPU 持续利用**：

```bash
# 查看当前训练进程
ps aux | grep "python.*ECL" | grep -v grep

# 查看 GPU 使用情况
nvidia-smi

# 准备下一个任务
# 当 v11 还在训练时，v12 的代码和脚本已经准备好
# v11 完成后，立即启动 v12（间隔 < 1 分钟）
```

**理想状态**：
- GPU 利用率始终 > 90%
- 训练任务之间的间隔 < 5 分钟
- 同时有 2-3 个版本在不同阶段（训练中、设计中、分析中）

### 3.5 监控命令速查

```bash
# 查看训练进程和运行时间
ps aux | grep "DConv_v11.*ECL" | grep -v grep

# 查看 GPU 使用
watch -n 1 nvidia-smi

# 实时查看 loss
tail -f logs/DConv_v11_*.log | grep -E "loss"

# 查看最新结果
tail -20 result_long_term_forecast.txt

# 检查是否完成
ls -lht results/ | grep "DConv_v11" | head -5
```

### 3.3 结果位置

训练完成后，结果保存在：

```
./checkpoints/long_term_forecast_ECL_96_96_DConv_v11_*/checkpoint.pth
./results/long_term_forecast_ECL_96_96_DConv_v11_*/
  ├── metrics.npy  # [mae, mse, rmse, mape, mspe]
  ├── pred.npy
  └── true.npy
./result_long_term_forecast.txt  # 汇总结果
```

---

## Phase 4: 分析结果

### 4.1 提取性能指标

```bash
# 从汇总文件中提取
grep "ECL_96_96_DConv_v11" result_long_term_forecast.txt
```

**记录到版本文档**：
```markdown
## Experiment Results

### ECL 96→96

| Metric | Value | vs TimeXer | vs v8b |
|--------|-------|------------|--------|
| MSE    | 0.XXX | +X.X%      | -X.X%  |
| MAE    | 0.XXX | +X.X%      | -X.X%  |
```

### 4.2 测量效率指标

```bash
python analysis/benchmark_model_efficiency.py \
  --task_name long_term_forecast \
  --model DConv_v11 \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 321 \
  --d_model 64 \
  --e_layers 6 \
  --save_json ./results/benchmark/DConv_v11_ECL_96_96.json
```

**记录参数量和速度**：
```markdown
## Efficiency

| Model | Parameters | Latency (ms) | Memory (MB) |
|-------|-----------|--------------|-------------|
| DConv_v11 | XXX K | XX.X | XXX |
| TimeXer   | XXX K | XX.X | XXX |
| DConv_v8b | 465 K | XX.X | XXX |
```

### 4.3 深度分析

**必须回答的问题**：

1. **性能是否达标？**
   - MSE 是否 < 0.1400？
   - 参数量是否 ≤ TimeXer？

2. **改进是否有效？**
   - 相比 v8b 提升了多少？
   - 是否朝着正确方向前进？

3. **存在什么问题？**
   - 训练是否稳定？
   - 是否过拟合或欠拟合？
   - 推理速度是否可接受？

4. **核心假设是否成立？**
   - 本轮改动是否验证了假设？
   - 如果失败，原因是什么？

**分析模板**：
```markdown
## Analysis

### Performance Analysis
- [MSE 分析]
- [MAE 分析]
- [与 TimeXer 的差距分析]

### Hypothesis Validation
- 核心假设: [重述假设]
- 验证结果: ✅ 成立 / ❌ 不成立
- 原因分析: [详细分析]

### Identified Issues
1. [问题1]
2. [问题2]

### Strengths
1. [优点1]
2. [优点2]
```

### 4.4 可视化对比（可选）

如果需要更深入分析：

```python
import numpy as np
import matplotlib.pyplot as plt

# 加载预测结果
pred = np.load('./results/long_term_forecast_ECL_96_96_DConv_v11_*/pred.npy')
true = np.load('./results/long_term_forecast_ECL_96_96_DConv_v11_*/true.npy')

# 可视化部分通道的预测效果
# [绘图代码]
```

---

## Phase 5: 决策下一步（快速决策）

### 5.1 快速判断是否达标

**决策树（< 5 分钟完成）**：

```
MSE < 0.1400 且 params ≤ TimeXer?
├─ 是 → 🎉 成功！进入 Phase 5.2
└─ 否 → 快速分析，立即启动下一版
    ├─ 有改进 (MSE 下降 > 2%) → 深化此方向 (v12)
    ├─ 无改进 (MSE 变化 < 2%) → 尝试新方向 (v12)
    └─ 负面影响 (MSE 上升) → 放弃此方向，回退 (v12)
```

### 5.2 如果成功

**快速完成清单**（30 分钟内）：

1. ✅ 在版本文档中标记为 **SUCCESS**
2. ✅ 测量完整的效率指标
3. ✅ 在其他 horizons 上快速验证（96→192, 96→336, 96→720）
4. ✅ 如果其他 horizons 也成功，扩展到其他数据集

**版本文档标记**：
```markdown
## Status

✅ **SUCCESS** - 已超越 TimeXer benchmark on ECL 96→96

## Quick Validation on Other Horizons

| Horizon | MSE | vs TimeXer |
|---------|-----|------------|
| 96→96   | 0.XXX | ✅ -X.X% |
| 96→192  | 0.XXX | ⏳ testing |
| 96→336  | 0.XXX | ⏳ testing |
| 96→720  | 0.XXX | ⏳ testing |
```

### 5.3 如果未达标（快速决策）

**⚡ 关键：不要花太多时间分析，快速决策并启动下一版**

#### 快速分析模板（5 分钟）

```markdown
## Quick Analysis (v11)

### Result
- MSE: 0.XXX (vs target 0.1400, gap: +X.X%)
- Trend: ✅ 改进 / ⚠️ 无变化 / ❌ 退步

### Core Issue (1-2 句话)
[最主要的问题是什么？]

### Next Action
- v12 方向: [具体改进]
- 预期: [预期效果]
- ETA: [预计完成时间]
```

#### 三种典型场景

**场景 1: 有改进但不够（最常见）**
```
v11: MSE 0.1520 (vs v10: 0.1596, 改进 4.8%)
→ 方向正确，继续深化
→ v12: 增强改进机制的强度
→ 立即启动 v12 训练
```

**场景 2: 无明显变化**
```
v11: MSE 0.1590 (vs v10: 0.1596, 变化 0.4%)
→ 改进无效或实现有问题
→ v12: 尝试完全不同的方向
→ 立即启动 v12 训练
```

**场景 3: 负面影响**
```
v11: MSE 0.1650 (vs v10: 0.1596, 退步 3.4%)
→ 方向错误，立即放弃
→ v12: 回退到 v10，尝试其他方向
→ 立即启动 v12 训练
```

### 5.4 立即启动下一版（< 5 分钟）

**🔥 关键：v11 分析完成后，立即启动 v12**

```bash
# v12 应该已经准备好了（在 v11 训练期间完成）
# 立即启动，不要拖延

# 1. 快速更新 v12 文档（基于 v11 结果）
vim docs/model/DConv/DConv_v12.md
# 只更新关键部分：Motivation, Expected Improvement

# 2. 立即启动训练
nohup bash scripts/long_term_forecast/ECL_script/DConv_v12.sh \
  > logs/DConv_v12_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 3. 开始监控 v12，同时设计 v13
tail -f logs/DConv_v12_*.log | grep -E "epoch|loss"
```

**时间控制**：
- v11 结果分析：< 5 分钟
- v12 文档更新：< 3 分钟
- v12 启动：< 2 分钟
- **总间隔：< 10 分钟**

### 5.5 多版本并行策略

**当有多个假设需要验证时**：

```bash
# 同时准备 2-3 个版本
models/DConv_v12a.py  # 假设 A
models/DConv_v12b.py  # 假设 B
models/DConv_v12c.py  # 假设 C

# 依次快速训练（每个 3-5 epochs 早期判断）
# 选出最有潜力的继续完整训练
```

**并行验证流程**：
```
00:00 - 启动 v12a (3 epochs)
00:30 - v12a epoch 3 完成，判断潜力
00:35 - 启动 v12b (3 epochs)
01:05 - v12b epoch 3 完成，判断潜力
01:10 - 启动 v12c (3 epochs)
01:40 - v12c epoch 3 完成，选出最优
01:45 - 对最优版本进行完整训练 (10 epochs)
```

**优势**：
- 2 小时内可以测试 3 个假设
- 快速筛选出最有潜力的方向
- GPU 持续利用，无空闲时间

### 5.6 迭代速度目标

**理想迭代速度**：
- 单个版本完整周期：**2-3 小时**
  - 训练：1-2 小时
  - 分析：5-10 分钟
  - 设计下一版：30-40 分钟（并行）
  - 启动间隔：< 10 分钟

- 每天可完成：**3-4 个完整迭代**
- 每周可完成：**15-20 个迭代**

**加速技巧**：
1. 使用 3-5 epochs 早期判断（30-45 分钟）
2. 并行设计下一版（训练期间完成）
3. 批量测试多个假设（每个 3 epochs）
4. 保持 GPU 队列始终有任务

---

## 快速检查清单

### 启动新版本前（< 5 分钟）

- [ ] 上一版本结果已快速分析（< 5 分钟）
- [ ] 新版本核心假设已明确（1 句话）
- [ ] 新版本代码已实现并验证可运行
- [ ] 训练脚本已准备好
- [ ] 日志目录已创建
- [ ] GPU 可用且无其他任务

### 训练启动后（立即）

- [ ] 后台训练已启动
- [ ] 进程 ID 已记录
- [ ] 日志监控已开启
- [ ] 开始设计下一版本（并行）

### Epoch 1 完成后（< 2 分钟）

- [ ] 检查训练 loss 是否下降
- [ ] 检查是否有 NaN/Inf
- [ ] 检查 GPU 显存使用是否正常
- [ ] 决定：继续 / 停止

### Epoch 3 完成后（< 5 分钟）

- [ ] 检查验证 loss 趋势
- [ ] 对比前几个版本的 epoch 3 表现
- [ ] 决定：继续完整训练 / 早停
- [ ] 如果早停，立即启动下一版

### 训练完成后（< 10 分钟）

- [ ] 提取 MSE/MAE 结果
- [ ] 快速判断：成功 / 有改进 / 无改进 / 退步
- [ ] 更新版本文档（只更新结果部分）
- [ ] 立即启动下一版本（< 5 分钟间隔）

### 每日结束时（< 30 分钟）

- [ ] 汇总今天测试的所有版本
- [ ] 识别最有潜力的方向
- [ ] 规划明天的实验队列
- [ ] 确保 GPU 有过夜任务（如果需要）

---

## 常见陷阱与最佳实践

### ❌ 效率杀手（必须避免）

1. **等待训练完成才开始设计下一版**
   - ❌ v11 训练 2 小时，期间什么都不做
   - ✅ v11 启动后立即开始设计 v12，训练完成时 v12 已准备好

2. **不监控早期 loss，浪费 GPU 时间**
   - ❌ 让明显失败的模型训练 10 epochs（2 小时）
   - ✅ Epoch 3 发现问题立即停止（30 分钟），启动下一版

3. **过度分析单个版本**
   - ❌ 花 2 小时分析为什么 v11 失败
   - ✅ 花 5 分钟快速判断，立即测试 v12

4. **一次改动太多，无法定位问题**
   - ❌ v11 同时改了 5 个模块，不知道哪个有效
   - ✅ v11 只改一个核心点，清楚知道效果

5. **在小任务上成功后，立即跑全部数据集**
   - ❌ ECL 96→96 成功后，立即跑 7 个数据集 × 4 个 horizons（1 天）
   - ✅ 先在 ECL 的 4 个 horizons 上验证（4 小时），确认稳定后再扩展

6. **GPU 空闲时间过长**
   - ❌ v11 完成后，花 1 小时准备 v12，GPU 闲置
   - ✅ v11 训练期间准备好 v12，完成后 5 分钟内启动

### ✅ 高效实践

1. **流水线作业**
   ```
   同时进行：
   - v11 训练中（GPU）
   - v12 设计中（CPU）
   - v10 分析中（文档）
   ```

2. **早期判断机制**
   ```
   Epoch 1: 检查致命问题（5 分钟）
   Epoch 3: 判断是否有潜力（15 分钟）
   Epoch 5: 最后决策点（25 分钟）
   ```

3. **批量快速测试**
   ```
   上午：测试 v12a, v12b, v12c（各 3 epochs）
   下午：选出最优，完整训练（10 epochs）
   晚上：分析结果，设计明天的版本
   ```

4. **版本命名策略**
   ```
   v11a, v11b, v11c - 同一假设的不同实现
   v12 - 新假设
   v12_fast - 快速验证版本（3 epochs）
   v12_full - 完整训练版本（10 epochs）
   ```

5. **日志管理**
   ```bash
   logs/
   ├── DConv_v11_20260415_080000.log  # 带时间戳
   ├── DConv_v12a_fast_20260415_100000.log  # 标记快速测试
   └── DConv_v12_full_20260415_140000.log  # 标记完整训练
   ```

6. **GPU 队列管理**
   ```bash
   # 准备 3 个版本的脚本
   scripts/long_term_forecast/ECL_script/
   ├── DConv_v12.sh  # 准备好
   ├── DConv_v13.sh  # 准备好
   └── DConv_v14.sh  # 准备好
   
   # 依次启动，保持 GPU 不闲置
   ```

### 🎯 速度优化技巧

1. **减少训练 epochs 进行快速验证**
   ```bash
   # 快速验证版本（3 epochs，30 分钟）
   --train_epochs 3
   
   # 完整训练版本（10 epochs，2 小时）
   --train_epochs 10
   ```

2. **使用更小的 batch size 加快迭代**
   ```bash
   # 如果显存充足，增大 batch size 加速训练
   --batch_size 32  # 从 16 增加到 32
   ```

3. **并行测试多个假设**
   ```bash
   # 同时启动多个快速测试（如果有多个 GPU）
   CUDA_VISIBLE_DEVICES=0 bash DConv_v12a.sh &
   CUDA_VISIBLE_DEVICES=1 bash DConv_v12b.sh &
   ```

4. **复用已有代码和脚本**
   ```bash
   # 不要从零开始，复制最接近的版本
   cp models/DConv_v11.py models/DConv_v12.py
   cp scripts/.../DConv_v11.sh scripts/.../DConv_v12.sh
   # 只修改必要的部分
   ```

### 📊 效率指标

**优秀的迭代效率**：
- GPU 利用率：> 90%
- 版本间隔：< 10 分钟
- 早停率：30-40%（说明在快速筛选）
- 每日迭代数：3-4 个完整版本

**需要改进的信号**：
- GPU 利用率：< 70%（太多空闲时间）
- 版本间隔：> 30 分钟（准备太慢）
- 早停率：< 10%（没有及时止损）
- 每日迭代数：< 2 个（速度太慢）

---

## 示例：完整的高效迭代周期

### 一天的工作流（3 个完整迭代）

#### 08:00 - 启动 v11
```bash
# 基于昨天的分析，v11 已经设计好
nohup bash scripts/long_term_forecast/ECL_script/DConv_v11.sh \
  > logs/DConv_v11_20260415_080000.log 2>&1 &

# 立即开始监控
tail -f logs/DConv_v11_20260415_080000.log | grep -E "epoch|loss"
```

#### 08:05 - 并行工作（v11 训练中）
- 监控 v11 的 epoch 1
- 同时分析昨天 v10 的详细结果
- 更新 v10 文档

#### 08:15 - v11 Epoch 1 完成
```
检查结果：
- Train Loss: 0.85 → 0.62 ✅ 下降正常
- Vali Loss: 0.92 ✅ 合理
- 决定：继续训练
```

#### 08:20 - 开始设计 v12（v11 继续训练）
```markdown
# v12 假设
基于 v11 的跨通道注意力有效，但可能不够强
→ v12: 使用多头跨通道注意力
```

#### 08:45 - v11 Epoch 3 完成
```
检查结果：
- Vali Loss: 0.92 → 0.78 → 0.71 ✅ 稳定下降
- 决定：继续完整训练
```

#### 08:50 - 继续实现 v12（v11 继续训练）
```bash
# 编写 v12 代码
vim models/DConv_v12.py

# 准备训练脚本
cp scripts/.../DConv_v11.sh scripts/.../DConv_v12.sh
vim scripts/.../DConv_v12.sh
```

#### 09:30 - v12 代码完成，快速验证
```bash
# 验证 v12 可以运行（1 epoch 测试）
python -u run.py ... --model DConv_v12 --train_epochs 1
# ✅ 验证通过
```

#### 10:00 - v11 训练完成
```
结果：
- MSE: 0.1520 (vs v10: 0.1596, 改进 4.8%) ✅
- 方向正确，但还不够
```

#### 10:05 - 立即启动 v12
```bash
# 快速更新 v12 文档（基于 v11 结果）
# 立即启动训练
nohup bash scripts/long_term_forecast/ECL_script/DConv_v12.sh \
  > logs/DConv_v12_20260415_100500.log 2>&1 &
```

#### 10:10 - 并行工作（v12 训练中）
- 监控 v12 的 epoch 1
- 完成 v11 的详细分析和文档
- 开始设计 v13

#### 10:25 - v12 Epoch 1 完成
```
检查结果：
- Train Loss: 0.88 → 0.59 ✅ 下降更快
- Vali Loss: 0.89 ✅ 比 v11 更好
- 决定：继续训练
```

#### 10:30 - 设计 v13（v12 继续训练）
```markdown
# v13 假设
如果 v12 成功，v13 进一步优化效率
如果 v12 失败，v13 尝试频域增强
```

#### 10:55 - v12 Epoch 3 完成
```
检查结果：
- Vali Loss: 0.89 → 0.73 → 0.68 ✅ 下降更快
- 决定：继续完整训练，v12 很有潜力！
```

#### 11:00 - 实现 v13（v12 继续训练）
```bash
# 基于 v12 的表现，决定 v13 方向
# 编写 v13 代码
vim models/DConv_v13.py
```

#### 12:00 - v12 训练完成
```
结果：
- MSE: 0.1450 (vs v11: 0.1520, 改进 4.6%) ✅
- 距离目标 0.1400 还有 3.6%
```

#### 12:05 - 立即启动 v13
```bash
nohup bash scripts/long_term_forecast/ECL_script/DConv_v13.sh \
  > logs/DConv_v13_20260415_120500.log 2>&1 &
```

#### 12:10 - 午休（v13 训练中）
- v13 自动训练
- 可以离开，下午回来查看结果

#### 14:00 - v13 训练完成
```
结果：
- MSE: 0.1380 (vs v12: 0.1450, 改进 4.8%) 🎉
- 成功超越 TimeXer (0.1400)！
```

#### 14:10 - 验证和扩展
```bash
# 在其他 horizons 上快速验证
bash scripts/long_term_forecast/ECL_script/DConv_v13_all_horizons.sh
```

#### 16:00 - 完成文档和总结
- 更新 v13 文档，标记为 SUCCESS
- 测量完整的效率指标
- 规划在其他数据集上的验证

### 一天总结

**完成的工作**：
- ✅ 3 个完整迭代（v11, v12, v13）
- ✅ 找到超越 TimeXer 的方案
- ✅ GPU 利用率 > 95%
- ✅ 版本间隔 < 10 分钟

**关键成功因素**：
1. 并行设计和训练
2. 早期监控和判断
3. 快速决策和启动
4. GPU 持续利用

---

## 实战技巧总结

### 🚀 速度优化

1. **训练启动后立即开始下一版设计**
   - 不要等待，立即并行工作

2. **使用 3 epochs 快速筛选**
   - 30 分钟判断方向，而不是 2 小时

3. **准备多个备选方案**
   - 同时设计 v12a, v12b, v12c
   - 快速测试，选出最优

4. **复用代码和脚本**
   - 不要从零开始
   - 复制最接近的版本

### 📊 监控要点

1. **Epoch 1 必看**
   - Loss 是否下降
   - 是否有 NaN/Inf
   - GPU 显存是否正常

2. **Epoch 3 决策点**
   - 对比前几个版本的表现
   - 判断是否继续

3. **实时监控命令**
   ```bash
   # 终端 1: 监控 loss
   tail -f logs/DConv_v11_*.log | grep -E "loss"
   
   # 终端 2: 监控 GPU
   watch -n 5 nvidia-smi
   
   # 终端 3: 设计下一版
   vim models/DConv_v12.py
   ```

### 🎯 决策原则

1. **快速决策**
   - 5 分钟内完成分析
   - 不要过度纠结

2. **及时止损**
   - Epoch 3 发现问题立即停止
   - 不要浪费 GPU 时间

3. **保持节奏**
   - 每 2-3 小时一个完整迭代
   - 保持 GPU 持续运转

4. **记录关键信息**
   - 每个版本的核心假设
   - 快速判断结果（1-2 句话）
   - 下一步方向

---

## 附录：常用命令

### 训练命令模板
```bash
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96 \
  --model <ModelName> \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --d_model 64 \
  --e_layers 6 \
  --train_epochs 10 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --itr 1
```

### Benchmark 命令模板
```bash
python analysis/benchmark_model_efficiency.py \
  --task_name long_term_forecast \
  --model <ModelName> \
  --seq_len 96 \
  --pred_len 96 \
  --enc_in 321 \
  --d_model 64 \
  --e_layers 6 \
  --save_json ./results/benchmark/<ModelName>_ECL_96_96.json
```

### 查看结果
```bash
# 查看最新结果
tail -20 result_long_term_forecast.txt

# 查找特定模型结果
grep "ECL_96_96_<ModelName>" result_long_term_forecast.txt

# 查看训练进程
ps aux | grep "python.*ECL"

# 查看 GPU 使用
nvidia-smi
```

---

## 总结

这个工作流的核心是：

1. **明确目标** - 超越 TimeXer on ECL 96→96
2. **单一假设** - 每次只验证一个核心改进
3. **真实验证** - 必须真实训练和测量
4. **快速迭代** - 小步快跑，及时调整
5. **完整记录** - 每个版本都有文档

遵循这个流程，可以系统地探索改进方向，避免盲目尝试，最终找到超越 benchmark 的最优方案。
