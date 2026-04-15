# Model Version Docs

这里用于存放项目后续的主版本记录文档。

默认规则：

- 一个模型版本，一篇 Markdown
- 路径统一为：`docs/model/<ModelFamily>/<Version>.md`
- 每篇文档统一记录：
  - 改进
  - 实验结果
  - 分析结果
  - 后续改动方向

例如：

- `docs/model/DConv/DConv_v9.md`
- `docs/model/CCEN/CCEN_v3b.md`

## 为什么新增这里

项目现有 `docs/research/` 结构适合做深入研究沉淀，但对日常版本迭代来说略重。  
因此新增 `docs/model/` 作为默认主入口：

- 快速看版本演化时，看 `docs/model/`
- 做跨版本总结、路线归档、决策沉淀时，再看 `docs/research/`

## 推荐模板

每篇版本文档至少包含以下部分：

- `Basic Info`
- `Background`
- `Improvement`
- `Hypothesis`
- `Training and Evaluation`
- `Experiment Results`
- `Analysis`
- `Next Direction`

详细规范见：

- `BENCHMARK_DRIVEN_ITERATION_SOP.md`
- `docs/guides/model_version_doc_requirements.md`
- `docs/guides/training_and_benchmark_execution.md`
