# 自动化工作流脚本使用指南

本文档说明如何使用 `scripts/workflow_tools/` 中的脚本工具进行高效的迭代实验。

## 📋 完整工作流程

### Phase 0: 检查 Benchmark

```bash
bash scripts/workflow_tools/01_check_benchmark.sh
```

**输出**: JSON 格式的 TimeXer 和 DConv_v8b 基准结果

---

### Phase 1: 反思问题（需要 Agent 思考）

- 分析当前模型瓶颈
- 提出改进假设（必须符合 DConv 核心约束：卷积为主）
- 创建版本文档 `docs/model/DConv/DConv_vXX.md`

---

### Phase 2: 改进模型

#### 2.1 实现新模型（需要 Agent 编写）

- 编写 `models/DConv_vXX.py`
- **遵守约束**: 卷积层参数占比 > 80%

#### 2.2 测量参数量

```bash
bash scripts/workflow_tools/02_measure_params.sh DConv_v11
```

**输出**: JSON 格式的参数量、卷积占比、效率指标

**检查**: 
- 总参数量 ≤ TimeXer
- 卷积层参数占比 > 80%

#### 2.3 快速测试

```bash
bash scripts/workflow_tools/03_quick_test.sh DConv_v11
```

**输出**: JSON 格式的测试状态（passed/failed）

---

### Phase 3: 训练模型

#### 3.1 启动训练

```bash
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10
```

**输出**: JSON 格式的进程信息（PID、日志路径等）

#### 3.2 监控训练

```bash
# 查看训练状态
bash scripts/workflow_tools/05_monitor_training.sh DConv_v11
```

**输出**: JSON 格式的训练进度和最近 epoch 信息

#### 3.3 早期判断（Epoch 3）

```bash
# 检查前 3 个 epoch
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3
```

**输出**: JSON 格式的早停建议

**如果建议停止**:
```bash
bash scripts/workflow_tools/07_stop_training.sh DConv_v11
```

#### 3.4 并行设计下一版（训练期间）

**在 v11 训练时，立即开始设计 v12**:
- 编写 `models/DConv_v12.py`
- 创建 `docs/model/DConv/DConv_v12.md`
- 准备好，等 v11 完成后立即启动

---

### Phase 4: 分析结果

#### 4.1 提取结果

```bash
bash scripts/workflow_tools/08_extract_results.sh DConv_v11
```

**输出**: JSON 格式的结果和与 benchmark 的对比

#### 4.2 深度分析（需要 Agent 思考）

- 改进是否符合预期？
- 核心假设是否验证？
- 下一步方向？

---

### Phase 5: 记录迭代

```bash
bash scripts/workflow_tools/09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue
```

**参数说明**:
- `DConv_v11`: 模型名称
- `0.1550`: MSE 结果
- `0.2450`: MAE 结果
- `465000`: 参数量
- `continue`: 决策（continue/stop/success）

**输出**: 追加到 `iteration_history.jsonl`

---

## 🚀 典型一天的工作流

```bash
# 08:00 - 检查 benchmark
bash scripts/workflow_tools/01_check_benchmark.sh

# 08:05 - 测量 v11 参数量
bash scripts/workflow_tools/02_measure_params.sh DConv_v11

# 08:10 - 快速测试
bash scripts/workflow_tools/03_quick_test.sh DConv_v11

# 08:15 - 启动训练
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10

# 08:20 - 开始设计 v12（并行）

# 08:30 - 检查 epoch 1
bash scripts/workflow_tools/05_monitor_training.sh DConv_v11

# 08:45 - 检查 epoch 3（决策点）
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3

# 10:00 - v11 完成，提取结果
bash scripts/workflow_tools/08_extract_results.sh DConv_v11

# 10:05 - 记录迭代
bash scripts/workflow_tools/09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue

# 10:10 - 立即启动 v12
bash scripts/workflow_tools/04_start_training.sh DConv_v12 10
```

---

## ✅ 优势

1. **标准化输出** - 所有脚本输出 JSON 格式，易于解析
2. **防止错误** - 封装正确的命令，减少人为失误
3. **自动记录** - 所有操作都有日志和历史
4. **早停支持** - 自动判断是否应该提前停止
5. **高效迭代** - 保持 GPU 持续利用

---

## 📁 输出文件

- `logs/` - 训练日志
- `results/benchmark/` - 参数量和效率测试结果（JSON）
- `iteration_history.jsonl` - 完整的迭代历史记录（JSONL）
- `/tmp/training_*.pid` - 训练进程 PID 文件

---

## 🔍 查看完整指南

```bash
bash scripts/workflow_tools/00_workflow_guide.sh
```

---

## 💡 关键原则

1. **训练启动后立即设计下一版** - 不要等待
2. **Epoch 3 是关键决策点** - 30 分钟判断方向
3. **保持 GPU 持续利用** - 版本间隔 < 10 分钟
4. **遵守 DConv 核心约束** - 卷积层参数 > 80%
5. **所有操作都记录** - 便于追溯和分析
