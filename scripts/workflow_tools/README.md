# Workflow Tools - 迭代实验自动化脚本

这个目录包含了一套完整的脚本工具，用于自动化迭代实验流程。

## 脚本列表

| 脚本 | 功能 | 用法 |
|------|------|------|
| `00_workflow_guide.sh` | 显示使用指南 | `bash 00_workflow_guide.sh` |
| `01_check_benchmark.sh` | 检查 benchmark 基准 | `bash 01_check_benchmark.sh` |
| `02_measure_params.sh` | 测量模型参数量 | `bash 02_measure_params.sh <model>` |
| `03_quick_test.sh` | 快速测试模型（1 epoch） | `bash 03_quick_test.sh <model>` |
| `04_start_training.sh` | 启动后台训练 | `bash 04_start_training.sh <model> [epochs]` |
| `05_monitor_training.sh` | 监控训练进度 | `bash 05_monitor_training.sh <model>` |
| `06_check_early_progress.sh` | 检查早期进度 | `bash 06_check_early_progress.sh <model> [epoch]` |
| `07_stop_training.sh` | 停止训练 | `bash 07_stop_training.sh <model>` |
| `08_extract_results.sh` | 提取结果 | `bash 08_extract_results.sh <model>` |
| `09_record_iteration.sh` | 记录迭代 | `bash 09_record_iteration.sh <model> <mse> <mae> <params> <decision>` |

## 快速开始

```bash
# 查看完整使用指南
bash scripts/workflow_tools/00_workflow_guide.sh

# 典型工作流
bash scripts/workflow_tools/01_check_benchmark.sh
bash scripts/workflow_tools/02_measure_params.sh DConv_v11
bash scripts/workflow_tools/03_quick_test.sh DConv_v11
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10
bash scripts/workflow_tools/05_monitor_training.sh DConv_v11
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3
bash scripts/workflow_tools/08_extract_results.sh DConv_v11
bash scripts/workflow_tools/09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue
```

## 特点

- ✅ **JSON 格式输出** - 所有脚本都输出结构化的 JSON 数据
- ✅ **防错设计** - 封装正确的命令，减少人为错误
- ✅ **自动记录** - 所有操作都有日志和历史记录
- ✅ **早停支持** - 自动判断是否应该提前停止训练

## 输出文件

- `logs/` - 训练日志
- `results/benchmark/` - 参数量和效率测试结果
- `iteration_history.jsonl` - 完整的迭代历史记录
