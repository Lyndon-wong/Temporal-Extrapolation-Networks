# 迭代实验工作流（精简版）

**目标：围绕 benchmark 快速迭代模型，每个版本留下可追溯记录**

**循环：复盘 → 改进 → 训练 → 对比 → 记录 → 决策**

---

## 核心原则

1. **Benchmark 先冻结** - 明确目标基线（TimeXer/DConv_v8b）
2. **一次一个假设** - 不混合多个大改动
3. **真实结果** - 所有结论来自实际运行，不估计不脑补
4. **标准入口** - 使用 `run.py` 或 `scripts/` 训练，用 workflow 脚本管理
5. **单一文档** - 每版本维护 `docs/model/<Family>/<Version>.md`

---

## 快速工作流

### Phase 0: 冻结 Benchmark

```bash
# 检查当前 benchmark
bash scripts/workflow_tools/01_check_benchmark.sh
```

**输出示例：**
- TimeXer (目标): MSE=0.1400, MAE=0.2419
- DConv_v8b (基线): MSE=0.1596, MAE=0.2448

**记录：**
- 当前 benchmark 版本
- 本轮对比数据集（默认：ECL 96→96）
- 主指标：MSE, MAE

---

### Phase 1: 创建版本文档

**创建：** `docs/model/<Family>/<Version>.md`

**必填内容：**
- 基线版本是谁
- 旧版本主要问题
- 本轮改进假设
- 成功/失败判断标准

**参考：** `docs/guides/model_version_doc_requirements.md`

---

### Phase 2: 实现改进

**代码位置：**
- 新模型：`models/<Version>.py`
- 训练脚本：`scripts/long_term_forecast/<Dataset>_script/<Version>.sh`

**要求：**
- 模型类名为 `Model` 或与文件同名
- 新参数需在 `run.py` 注册
- 记录改动到版本文档

---

### Phase 3: 验证可运行性

```bash
# 测量参数量和效率
bash scripts/workflow_tools/02_measure_params.sh <model_name>

# 快速测试（1 epoch）
bash scripts/workflow_tools/03_quick_test.sh <model_name>
```

**检查：**
- 模型能被 `run.py --model <Version>` 加载
- 参数能正常解析
- 至少能跑通 1 个 epoch

---

### Phase 4: 启动训练

```bash
# 启动后台训练（默认 10 epochs）
bash scripts/workflow_tools/04_start_training.sh <model_name> [epochs]

# 监控训练进度
bash scripts/workflow_tools/05_monitor_training.sh <model_name>

# 检查早期进度（判断是否早停）
bash scripts/workflow_tools/06_check_early_progress.sh <model_name> [epoch_num]

# 如需停止
bash scripts/workflow_tools/07_stop_training.sh <model_name>
```

**训练结果位置：**
- 日志：`logs/<model_name>_train_*.log`
- 检查点：`checkpoints/<setting>/checkpoint.pth`
- 指标：`results/<setting>/metrics.npy` (顺序: mae, mse, rmse, mape, mspe)
- 汇总：`result_long_term_forecast.txt`

---

### Phase 5: 提取结果

```bash
# 提取训练结果并与 benchmark 对比
bash scripts/workflow_tools/08_extract_results.sh <model_name>
```

**输出：**
- 模型 MSE/MAE
- vs TimeXer 对比
- vs DConv_v8b 对比
- JSON 格式完整结果

---

### Phase 6: 记录迭代

```bash
# 记录本次迭代到历史
bash scripts/workflow_tools/09_record_iteration.sh <model_name> <mse> <mae> <params> <decision>
```

**回写版本文档：**
- `Training and Evaluation` - 训练命令和配置
- `Experiment Results` - 真实指标（来自 metrics.npy 或 result_long_term_forecast.txt）
- `Analysis` - 改进效果分析
- `Next Direction` - 下一步方向

---

### Phase 7: 决策

**两种结论：**

1. **未超越 benchmark** → 继续下一轮
   - 基于 `Next Direction` 启动新版本
   
2. **超越 benchmark** → 停止循环
   - 标记为新稳定版本

---

## 典型一天工作流

```bash
# 08:00 - 启动 v11
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10

# 08:15 - 检查 epoch 1
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 1

# 08:30 - 检查 epoch 3（决策点）
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3

# 10:00 - v11 完成，提取结果
bash scripts/workflow_tools/08_extract_results.sh DConv_v11
bash scripts/workflow_tools/09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue

# 10:05 - 启动 v12
bash scripts/workflow_tools/04_start_training.sh DConv_v12 10
```

---

## 禁止行为

- ❌ 没有真实运行就填写结果
- ❌ 只引用最优点位，回避整体 benchmark
- ❌ 中途更换对照口径
- ❌ 多个主改动混在一个版本
- ❌ 不写版本文档
- ❌ 手填参数量或时延

**允许：** 命令失败时记录 `blocked`，但不允许捏造结果

---

## 快速检查清单

- [ ] Benchmark 已冻结（运行 `01_check_benchmark.sh`）
- [ ] 版本文档已创建（`docs/model/<Family>/<Version>.md`）
- [ ] 只有一个主改动
- [ ] 模型已放入 `models/` 并可加载
- [ ] 参数量已测量（`02_measure_params.sh`）
- [ ] 快速测试通过（`03_quick_test.sh`）
- [ ] 训练已完成（`04_start_training.sh` + `05_monitor_training.sh`）
- [ ] 结果已提取（`08_extract_results.sh`）
- [ ] 版本文档已补齐结果和分析
- [ ] 已明确"继续"或"停止"

---

## 参考文档

- 完整 SOP：`BENCHMARK_DRIVEN_ITERATION_SOP.md`
- 文档要求：`docs/guides/model_version_doc_requirements.md`
- 训练执行：`docs/guides/training_and_benchmark_execution.md`
- 指标优先级：`docs/guides/model_metrics_guideline.md`
- 脚本使用：`scripts/workflow_tools/README.md`

---

## 脚本工具速查

| 脚本 | 功能 | 用法 |
|------|------|------|
| `00_workflow_guide.sh` | 显示完整指南 | `bash scripts/workflow_tools/00_workflow_guide.sh` |
| `01_check_benchmark.sh` | 检查 benchmark | `bash scripts/workflow_tools/01_check_benchmark.sh` |
| `02_measure_params.sh` | 测量参数量 | `bash scripts/workflow_tools/02_measure_params.sh <model>` |
| `03_quick_test.sh` | 快速测试 | `bash scripts/workflow_tools/03_quick_test.sh <model>` |
| `04_start_training.sh` | 启动训练 | `bash scripts/workflow_tools/04_start_training.sh <model> [epochs]` |
| `05_monitor_training.sh` | 监控进度 | `bash scripts/workflow_tools/05_monitor_training.sh <model>` |
| `06_check_early_progress.sh` | 检查早停 | `bash scripts/workflow_tools/06_check_early_progress.sh <model> [epoch]` |
| `07_stop_training.sh` | 停止训练 | `bash scripts/workflow_tools/07_stop_training.sh <model>` |
| `08_extract_results.sh` | 提取结果 | `bash scripts/workflow_tools/08_extract_results.sh <model>` |
| `09_record_iteration.sh` | 记录迭代 | `bash scripts/workflow_tools/09_record_iteration.sh <model> <mse> <mae> <params> <decision>` |
