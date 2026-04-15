# 文档总目录

`docs/` 用来沉淀“值得长期保留、后续能复用、能支撑持续迭代”的文档资产。

目标不是简单存放 Markdown，而是让后续关于：

- 模型改进点
- 实验结果
- 分析报告
- 指标规范
- 关键决策

都有稳定、可预期的落点。

## 目录结构

```text
docs/
├── README.md
├── guides/
├── model/
├── research/
│   ├── README.md
│   ├── decision-log/
│   ├── dataset-analysis/
│   ├── experiment-reports/
│   │   ├── CCEN/
│   │   └── DConv/
│   ├── model-development/
│   │   ├── CCEN/
│   │   ├── DConv/
│   │   └── comparative/
│   └── model-improvements/
│       ├── CCEN/
│       └── DConv/
└── templates/
```

## 放置规则

- `docs/model/<ModelFamily>/<Version>.md`
  默认主记录入口。一个模型版本对应一篇文档，统一记录改进、实验结果、分析结果和后续方向。
- `docs/research/model-improvements/<ModelFamily>/`
  保留为补充设计草案区，只有在需要提前展开详细设计时再使用。
- `docs/research/model-development/<ModelFamily>/`
  记录单条模型路线的阶段性总结、演化历史、版本归纳。
- `docs/research/model-development/comparative/`
  记录跨模型路线的对照总结与联合回顾。
- `docs/research/experiment-reports/<ModelFamily>/`
  保留为大型对比、消融与阶段性汇总区，不再作为每个版本的默认落点。
- `docs/research/dataset-analysis/`
  记录数据集特征、分布漂移、可预测性、失效原因等分析。
- `docs/research/decision-log/`
  记录值得长期追踪的关键决策，例如“为什么停止某条路线”“为什么切换评估口径”。
- `docs/guides/`
  记录可复用规范，例如指标定义、参数统计口径、写报告约定。
- `docs/templates/`
  放标准模板，保证新文档结构一致。

## 推荐工作流

1. 先创建 `docs/model/<ModelFamily>/<Version>.md`，写清改动动机和假设。
2. 训练或对比完成后，直接把实验结果、分析结果和下一步结论回写到同一篇版本文档。
3. 如果需要更普遍的问题分析，再整理为 `dataset-analysis/`、`model-development/<ModelFamily>/` 或 `model-development/comparative/` 文档。
4. 如果结论会影响后续一段时间的路线选择，再补一条 `decision-log/`。

如果需要由 agent 按固定闭环持续推进模型优化，优先参考：

- [`BENCHMARK_DRIVEN_ITERATION_SOP.md`](../BENCHMARK_DRIVEN_ITERATION_SOP.md)
- [`docs/guides/model_version_doc_requirements.md`](./guides/model_version_doc_requirements.md)
- [`docs/guides/training_and_benchmark_execution.md`](./guides/training_and_benchmark_execution.md)

## 命名建议

- 版本主文档优先使用：
  `docs/model/<ModelFamily>/<Version>.md`
- 推荐版本文件名：
  `DConv_v9.md`
- 如果希望带日期，可使用：
  `YYYY-MM-DD_DConv_v9.md`
- 只有在补充分析或大型汇总时，才继续使用 `research/` 下的主题化命名

当前已经按模型家族预留了目录，例如：

- `docs/model/CCEN/`
- `docs/model/DConv/`
- `docs/research/model-improvements/CCEN/`
- `docs/research/model-improvements/DConv/`
- `docs/research/experiment-reports/DConv/`
- `docs/research/model-development/comparative/`

## 入口索引

- 研究文档说明见 [`docs/research/README.md`](./research/README.md)
- 版本文档入口见 [`docs/model/README.md`](./model/README.md)
- 模板说明见 [`docs/templates/README.md`](./templates/README.md)

## 当前已归档文档

- 模型路线总结
  [`docs/research/model-development/comparative/CCEN_DConv_development_history.md`](./research/model-development/comparative/CCEN_DConv_development_history.md)
- 实验报告
  [`docs/research/experiment-reports/DConv/DConv_experiment_report.md`](./research/experiment-reports/DConv/DConv_experiment_report.md)
- 实验报告
  [`docs/research/experiment-reports/DConv/DConv_v8b_report.md`](./research/experiment-reports/DConv/DConv_v8b_report.md)
- 实验报告
  [`docs/research/experiment-reports/DConv/depth_comparison.md`](./research/experiment-reports/DConv/depth_comparison.md)
- 数据集分析
  [`docs/research/dataset-analysis/ECL_dataset_analysis_report.md`](./research/dataset-analysis/ECL_dataset_analysis_report.md)
- 指标规范
  [`docs/guides/model_metrics_guideline.md`](./guides/model_metrics_guideline.md)
- 版本文档要求
  [`docs/guides/model_version_doc_requirements.md`](./guides/model_version_doc_requirements.md)
- 训练与 benchmark 执行规范
  [`docs/guides/training_and_benchmark_execution.md`](./guides/training_and_benchmark_execution.md)
- 迭代流程规范
  [`BENCHMARK_DRIVEN_ITERATION_SOP.md`](../BENCHMARK_DRIVEN_ITERATION_SOP.md)
