# Benchmark-Driven Model Iteration SOP

本文是项目级轻量执行手册。  
目标只有一个：让 agent 围绕既定 benchmark 按固定步骤推进模型迭代，并且每个版本都留下真实、可追溯的记录。

默认循环：

`复盘旧版本 -> 提出单一改进 -> 真实训练/测试 -> 真实 benchmark 统计 -> 记录结论 -> 决定继续或停止`

默认记录入口：

- `docs/model/<ModelFamily>/<Version>.md`

详细要求不要堆在本文件里，执行到某一步时再查：

- 文档要求：`docs/guides/model_version_doc_requirements.md`
- 训练与 benchmark 执行要求：`docs/guides/training_and_benchmark_execution.md`
- 指标优先级：`docs/guides/model_metrics_guideline.md`

## 一、核心原则

1. benchmark 先冻结，再开始本轮迭代。
2. 一轮只验证一个主假设，不允许把多个大改动混在一起。
3. 所有结论必须来自真实运行结果，不允许估计、脑补或伪造。
4. 训练必须走项目现有入口：`run.py` 或 `scripts/` 下脚本。
5. 效率 benchmark 必须走项目现有入口：`analysis/benchmark_model_efficiency.py`。
6. 每个正式版本只维护一篇主文档：`docs/model/<ModelFamily>/<Version>.md`。
7. 未超越 benchmark 就继续下一轮；超越 benchmark 就停止当前循环并收口。

## 二、执行步骤

## Phase 0. 冻结 benchmark 与本轮范围

开始前必须先写清：

- 当前 benchmark 是哪个版本
- 当前 anchor 是哪个版本
- 本轮要比较的数据集和 horizon
- 本轮主指标、辅助指标、效率指标

当前项目主线默认参考：

- 任务：`long_term_forecast`
- 指标优先级：先看综合性能，再看速度，再看参数量

当前阶段默认依据：

- 指标口径：`docs/guides/model_metrics_guideline.md`
- 版本主文档：`docs/model/<ModelFamily>/<Version>.md`

## Phase 1. 创建版本文档并复盘旧版本

先创建：

- `docs/model/<ModelFamily>/<Version>.md`

然后至少先填写：

- 当前基线是谁
- 旧版本主要问题是什么
- 本轮准备改什么
- 成功和失败分别如何判断

如果有上一版文档，必须先读取：

- `docs/model/<ModelFamily>/<PreviousVersion>.md`

具体文档字段要求见：

- `docs/guides/model_version_doc_requirements.md`

## Phase 2. 提出新改进并落到代码

只实现本轮主假设对应的改动。  
如果中途又想加第二个大改动，应拆成下一版本，而不是混进当前版本。

### 2.1 新模型代码放置位置

如果本轮需要新增一个模型版本，模型代码默认放在：

- `models/<Version>.py`

例如：

- `models/DConv_v9.py`
- `models/CCEN_v3b.py`

### 2.2 模型如何被框架识别

当前项目的 `exp/exp_basic.py` 会自动扫描 `models/` 目录下的 `.py` 文件。  
因此默认不需要手动去 `models/__init__.py` 注册。

agent 需要保证新模型文件满足下面任一条件：

- 文件内提供 `Model` 类
- 或文件内提供与文件同名的类

这样 `run.py --model <Version>` 才能被正常加载。

### 2.3 什么时候需要修改 `run.py`

如果新模型只复用已有参数，不需要改 `run.py`。  
如果新模型引入了新的命令行参数，例如新分支开关、新超参数，则必须在：

- `run.py`

中增加对应 `argparse` 参数，确保训练脚本可以显式传参。

### 2.4 什么时候需要新增脚本

如果本轮实验会重复运行，建议新增或复制脚本到：

- `scripts/long_term_forecast/<DatasetGroup>/`

常见位置包括：

- `scripts/long_term_forecast/ETT_script/`
- `scripts/long_term_forecast/ECL_script/`
- `scripts/long_term_forecast/Traffic_script/`
- `scripts/long_term_forecast/Weather_script/`
- `scripts/long_term_forecast/Exchange_script/`

实现后，必须把以下信息回写到版本文档：

- 改了哪些模块
- 新模型文件放在哪里
- 是否新增了 `run.py` 参数
- 是否新增了训练脚本

## Phase 3. 先做可运行性校验

在正式长训前，必须先确认新模型能被真实加载和执行。

最低要求：

1. `run.py` 能用 `--model <Version>` 成功实例化模型
2. 新参数能被 `run.py` 正常解析
3. 至少一条最小训练命令可以真正跑起来

推荐做法：

- 优先复制现有脚本做小改动
- 或显式执行一条最小 `python -u run.py ...` 命令

如果这一步失败，不允许进入正式结果记录，只能在版本文档里标记为 `blocked`。

## Phase 4. 执行真实训练与测试

必须使用项目真实入口，不允许只根据代码结构“推测结果”。

优先级如下：

1. 优先使用 `scripts/` 下已有脚本或其复制版本
2. 如果没有现成脚本，再显式执行 `python -u run.py ...`
3. 所有正式实验都要把实际执行命令写入版本文档

当前项目训练/测试主入口：

- `run.py`
- `scripts/long_term_forecast/...`

常见训练脚本示例：

- `bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh`
- `bash ./scripts/long_term_forecast/ECL_script/TimesNet.sh`

如果没有现成脚本，则显式执行：

- `python -u run.py --task_name long_term_forecast --is_training 1 ...`

`long_term_forecast` 的测试结果会真实落盘到：

- `./checkpoints/<setting>/checkpoint.pth`
- `./results/<setting>/metrics.npy`
- `./results/<setting>/pred.npy`
- `./results/<setting>/true.npy`
- `./test_results/<setting>/`
- `result_long_term_forecast.txt`

其中：

- `metrics.npy` 内容顺序为 `[mae, mse, rmse, mape, mspe]`

具体执行约束、命令示例、结果位置见：

- `docs/guides/training_and_benchmark_execution.md`

## Phase 5. 执行真实 benchmark 统计

参数量和速度统计必须通过下面脚本真实执行：

- `python analysis/benchmark_model_efficiency.py ...`

不允许手填参数量，不允许凭经验估计 latency。  
建议每次正式 benchmark 都保存 JSON 结果，便于回填文档和后续对比。

当前阶段正式 benchmark 入口固定为：

- `analysis/benchmark_model_efficiency.py`

推荐执行方式：

- `python analysis/benchmark_model_efficiency.py --task_name long_term_forecast --model <Version> ... --save_json ./results/benchmark/<Version>.json`

具体命令模板见：

- `docs/guides/training_and_benchmark_execution.md`

## Phase 6. 回写结果、分析并做决策

训练和 benchmark 完成后，必须把结果写回同一篇版本文档，至少补齐：

- `Training and Evaluation`
- `Experiment Results`
- `Analysis`
- `Next Direction`

必须明确回答：

- 有没有超过 benchmark
- 哪些点变好，哪些点变差
- 这个版本要不要保留
- 下一轮从哪里继续

结果填写时，必须回填真实来源：

- 训练结果来自 `./results/<setting>/metrics.npy` 或 `result_long_term_forecast.txt`
- benchmark 结果来自 `./results/benchmark/<Version>.json` 或脚本终端输出

如果命令失败、数据缺失或环境不完整，允许记录 `blocked`，但不允许伪造结论。

具体文档要求见：

- `docs/guides/model_version_doc_requirements.md`

## Phase 7. 决定继续还是停止

只有两种默认结论：

1. 未超越 benchmark  
   继续下一轮，并基于当前版本文档里的 `Next Direction` 启动新版本。

2. 超越 benchmark  
   停止当前循环，把该版本作为新的稳定版本。

如果因为资源不足、方向被证伪或 benchmark 变化而提前停止，也必须在版本文档中明确写出原因。

## 三、禁止行为

以下行为默认禁止：

- 没有真实运行就填写实验结果
- 只引用最优点位，回避整体 benchmark
- benchmark 进行中途更换对照口径
- 把多个主改动塞进同一版本却不说明
- 不写版本文档，只留下代码和口头结论
- benchmark 脚本未执行，却手写参数量或时延

如果命令失败、数据不存在或环境不完整，允许记录“blocked”，但不允许捏造结果。

## 四、停止条件

当前循环默认在以下条件下停止：

- 新版本已通过真实训练和真实 benchmark 验证
- 新版本在既定 benchmark 口径下超越 benchmark
- 该版本文档已经完整写好，能支撑下一位 agent 或研究者继续接手

## 五、最小检查清单

- [ ] benchmark 已冻结
- [ ] 新版本文档已创建
- [ ] 本轮只有一个主改动主题
- [ ] 新模型已正确放入 `models/`，并可被 `run.py --model <Version>` 加载
- [ ] 如有新参数，已在 `run.py` 中注册
- [ ] 训练已通过 `run.py` 或 `scripts/` 真实执行
- [ ] 效率 benchmark 已通过 `analysis/benchmark_model_efficiency.py` 真实执行
- [ ] 结果来自真实文件或真实日志
- [ ] 版本文档已补齐结果、分析和下一步结论
- [ ] 已明确写出“继续”或“停止”
