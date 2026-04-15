#!/bin/bash
# 00_workflow_guide.sh
# 功能: 显示工作流脚本使用指南
# 用法: bash 00_workflow_guide.sh

cat << 'EOF'
========================================
Iterative Exploration Workflow Tools
========================================

这些脚本将迭代实验流程自动化，让 agent 专注于思考和设计。
所有脚本都输出 JSON 格式的结果，便于解析和记录。

📋 完整工作流程
========================================

Phase 0: 冻结 Benchmark
----------------------------------------
01_check_benchmark.sh
   - 检查当前 benchmark 基准
   - 输出 TimeXer 和 DConv_v8b 的结果
   - JSON 格式输出

Phase 1: 反思问题
----------------------------------------
[需要 Agent 思考]
- 分析当前模型瓶颈
- 提出改进假设
- 创建版本文档

Phase 2: 改进模型
----------------------------------------
[需要 Agent 实现]
- 编写新模型代码: models/DConv_vXX.py
- 遵守 DConv 核心设计约束（卷积为主）

02_measure_params.sh <model_name>
   - 测量模型参数量和效率
   - 验证卷积层参数占比 > 80%
   - 保存 JSON 结果到 results/benchmark/

03_quick_test.sh <model_name>
   - 快速测试模型可运行性（1 epoch）
   - 验证模型可以正常加载和训练
   - 返回测试状态

Phase 3: 训练模型
----------------------------------------
04_start_training.sh <model_name> [epochs]
   - 启动后台训练
   - 返回进程 PID 和日志路径
   - JSON 格式输出训练信息

05_monitor_training.sh <model_name>
   - 监控训练进度
   - 显示最近的 epoch 信息
   - 检查错误和异常

06_check_early_progress.sh <model_name> [epoch_num]
   - 检查前 N 个 epoch 的表现
   - 判断是否应该早停
   - JSON 格式输出建议

07_stop_training.sh <model_name>
   - 停止训练进程
   - 清理 PID 文件
   - JSON 格式输出停止信息

Phase 4: 分析结果
----------------------------------------
08_extract_results.sh <model_name>
   - 提取训练完成后的结果
   - 与 benchmark 对比
   - JSON 格式输出完整对比

[需要 Agent 分析]
- 深度分析改进效果
- 验证核心假设

Phase 5: 决策下一步
----------------------------------------
09_record_iteration.sh <model_name> <mse> <mae> <params> <decision>
   - 记录本次迭代结果
   - 追加到 iteration_history.jsonl
   - JSON 格式记录

[需要 Agent 决策]
- 判断是否达标
- 提出下一版本方向

========================================
📝 使用示例
========================================

# 1. 检查 benchmark
bash scripts/workflow_tools/01_check_benchmark.sh

# 2. 测量新模型参数量
bash scripts/workflow_tools/02_measure_params.sh DConv_v11

# 3. 快速测试
bash scripts/workflow_tools/03_quick_test.sh DConv_v11

# 4. 启动训练（10 epochs）
bash scripts/workflow_tools/04_start_training.sh DConv_v11 10

# 5. 监控训练
bash scripts/workflow_tools/05_monitor_training.sh DConv_v11

# 6. 检查前 3 个 epoch（判断是否早停）
bash scripts/workflow_tools/06_check_early_progress.sh DConv_v11 3

# 7. 如果需要早停
bash scripts/workflow_tools/07_stop_training.sh DConv_v11

# 8. 训练完成后提取结果
bash scripts/workflow_tools/08_extract_results.sh DConv_v11

# 9. 记录迭代
bash scripts/workflow_tools/09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue

========================================
🎯 典型一天的工作流
========================================

08:00 - 启动 v11
  bash 04_start_training.sh DConv_v11 10

08:15 - 检查 epoch 1
  bash 06_check_early_progress.sh DConv_v11 1

08:30 - 检查 epoch 3（决策点）
  bash 06_check_early_progress.sh DConv_v11 3

10:00 - v11 完成，提取结果
  bash 08_extract_results.sh DConv_v11
  bash 09_record_iteration.sh DConv_v11 0.1550 0.2450 465000 continue

10:05 - 启动 v12
  bash 04_start_training.sh DConv_v12 10

========================================
✅ 优势
========================================

1. 标准化输出
   - 所有脚本都输出 JSON 格式
   - 便于解析和自动化处理

2. 防止错误
   - 脚本封装了正确的命令
   - Agent 不需要记忆复杂的参数

3. 可追溯
   - 所有操作都有日志
   - iteration_history.jsonl 记录完整历史

4. 高效
   - 后台训练 + 实时监控
   - 早停机制节省时间

========================================
📁 文件位置
========================================

脚本目录: scripts/workflow_tools/
日志目录: logs/
结果目录: results/benchmark/
历史记录: iteration_history.jsonl

========================================
EOF
