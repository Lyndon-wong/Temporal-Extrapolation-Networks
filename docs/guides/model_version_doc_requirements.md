# Model Version Doc Requirements

本文件规定 `docs/model/<ModelFamily>/<Version>.md` 的最小必填内容。  
目标是让每个版本文档都能独立回答：

- 为什么改
- 改了什么
- 怎么训练和评测
- 结果如何
- 下一步做什么

## 一、路径规则

每个正式版本对应一篇文档：

- `docs/model/<ModelFamily>/<Version>.md`

例如：

- `docs/model/DConv/DConv_v9.md`
- `docs/model/CCEN/CCEN_v3b.md`

## 二、必填章节

每篇版本文档至少包含以下章节。

## 1. Basic Info

至少填写：

- Date
- Model family
- Version
- Parent version / anchor
- Benchmark
- Task

## 2. Background

至少填写：

- Current baseline
- Current pain point
- Goal of this iteration
- Why this change is worth trying

## 3. Improvement

至少填写：

- Structural changes
- Training changes
- Script changes
- New hyperparameters
- Scope not changed

## 4. Hypothesis

至少填写：

- Expected gain
- Main risk
- Success criteria
- Failure signal

## 5. Training and Evaluation

至少填写：

- Command or script
- Datasets
- Horizons
- Key hyperparameters
- Checkpoint path
- Result path

## 6. Experiment Results

至少填写：

- benchmark 对比表
- 主指标结果
- 辅助指标结果
- 参数量
- 推理速度

## 7. Analysis

至少填写：

- What improved
- What got worse
- What hypothesis is supported
- What hypothesis is falsified

## 8. Next Direction

至少填写：

- Is this version worth keeping
- Does it beat benchmark
- Next iteration focus
- Stop / continue decision

## 三、结果填写规则

1. 训练结果必须来自真实文件或真实日志。
2. benchmark 结果必须来自真实脚本输出。
3. 如果某项结果没有拿到，写清 `blocked` 和原因，不允许空着装作完成。
4. 不允许只写“效果更好”，必须给出具体指标或至少给出对比结论。

## 四、推荐表格

```md
| Setting | MSE | MAE | Params | Latency | Notes |
|---|---:|---:|---:|---:|---|
| benchmark |  |  |  |  |  |
| current |  |  |  |  |  |
```

## 五、推荐模板

```md
# <Version>

## Basic Info
- Date:
- Model family:
- Version:
- Parent version / anchor:
- Benchmark:
- Task:

## Background
- Current baseline:
- Current pain point:
- Goal of this iteration:
- Why this change is worth trying:

## Improvement
- Structural changes:
- Training changes:
- Script changes:
- New hyperparameters:
- Scope not changed:

## Hypothesis
- Expected gain:
- Main risk:
- Success criteria:
- Failure signal:

## Training and Evaluation
- Command or script:
- Datasets:
- Horizons:
- Key hyperparameters:
- Checkpoint path:
- Result path:

## Experiment Results
| Setting | MSE | MAE | Params | Latency | Notes |
|---|---:|---:|---:|---:|---|
| benchmark |  |  |  |  |  |
| current |  |  |  |  |  |

## Analysis
- What improved:
- What got worse:
- What hypothesis is supported:
- What hypothesis is falsified:

## Next Direction
- Is this version worth keeping:
- Does it beat benchmark:
- Next iteration focus:
- Stop / continue decision:
```
