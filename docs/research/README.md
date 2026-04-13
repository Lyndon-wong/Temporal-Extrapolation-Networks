# Research Docs

`docs/research/` 用于存放研究过程中的正式记录。

## 子目录职责

- `model-improvements/<ModelFamily>/`
  单次模型改动记录，强调“改了什么、为什么改、预期验证什么”。
- `experiment-reports/<ModelFamily>/`
  实验结果与对比结论，强调“配置、结果、结论、下一步”。
- `dataset-analysis/`
  针对数据集本身的分析报告。
- `model-development/<ModelFamily>/`
  面向单条模型路线的阶段性总结与历史回顾。
- `model-development/comparative/`
  面向多模型或多路线的联合总结。
- `decision-log/`
  面向项目级或路线级的长期决策记录。

## 当前建议的模型家族

- `CCEN`
- `DConv`

后续如果新增模型家族，直接在对应目录下补新子目录即可，例如：

- `docs/research/model-improvements/FastTEN/`
- `docs/research/experiment-reports/FastTEN/`
- `docs/research/model-development/FastTEN/`

## 推荐演进路径

一个比较完整的研究闭环通常是：

`model-improvements/<ModelFamily> -> experiment-reports/<ModelFamily> -> dataset-analysis / model-development/<ModelFamily> / model-development/comparative -> decision-log`

不是每次都需要走完整条链路，但建议至少保证：

- 有改动时，留下改动记录
- 有结果时，留下实验报告
- 有路线判断时，留下明确决策
