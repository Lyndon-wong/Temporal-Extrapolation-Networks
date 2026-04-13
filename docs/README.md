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

- `docs/research/model-improvements/<ModelFamily>/`
  记录单次模型改动、结构尝试、设计假设、改进方向。
- `docs/research/model-development/<ModelFamily>/`
  记录单条模型路线的阶段性总结、演化历史、版本归纳。
- `docs/research/model-development/comparative/`
  记录跨模型路线的对照总结与联合回顾。
- `docs/research/experiment-reports/<ModelFamily>/`
  记录单模型家族下的实验结果、成组对比、消融与阶段性总结。
- `docs/research/dataset-analysis/`
  记录数据集特征、分布漂移、可预测性、失效原因等分析。
- `docs/research/decision-log/`
  记录值得长期追踪的关键决策，例如“为什么停止某条路线”“为什么切换评估口径”。
- `docs/guides/`
  记录可复用规范，例如指标定义、参数统计口径、写报告约定。
- `docs/templates/`
  放标准模板，保证新文档结构一致。

## 推荐工作流

1. 先在 `docs/research/model-improvements/<ModelFamily>/` 记录改动动机和假设。
2. 训练或对比完成后，在 `docs/research/experiment-reports/<ModelFamily>/` 记录结果。
3. 如果发现更普遍的问题，再整理为 `dataset-analysis/`、`model-development/<ModelFamily>/` 或 `model-development/comparative/` 文档。
4. 如果结论会影响后续一段时间的路线选择，再补一条 `decision-log/`。

## 命名建议

- 阶段性记录优先带日期：
  `YYYY-MM-DD_topic.md`
- 单模型改进记录建议带模型名：
  `YYYY-MM-DD_DConv_v8b_dual_domain_note.md`
- 实验报告建议体现对象和主题：
  `YYYY-MM-DD_ECL_ablation_report.md`

当前已经按模型家族预留了目录，例如：

- `docs/research/model-improvements/CCEN/`
- `docs/research/model-improvements/DConv/`
- `docs/research/experiment-reports/DConv/`
- `docs/research/model-development/comparative/`

## 入口索引

- 研究文档说明见 [`docs/research/README.md`](./research/README.md)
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
