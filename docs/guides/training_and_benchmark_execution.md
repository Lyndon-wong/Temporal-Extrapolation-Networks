# Training And Benchmark Execution

本文件规定 agent 在本项目里如何真实执行训练、测试与效率 benchmark。  
目标是防止 agent 自行猜测命令、伪造结果或绕开项目已有入口。

## 一、训练与测试的真实入口

当前项目统一训练入口：

- `run.py`

当前项目推荐实验脚本入口：

- `scripts/long_term_forecast/...`
- `scripts/short_term_forecast/...`
- `scripts/imputation/...`
- `scripts/anomaly_detection/...`
- `scripts/classification/...`

对当前主线任务，默认使用：

- `long_term_forecast`

## 二、正式实验的执行优先级

正式实验按以下顺序执行：

1. 优先复用 `scripts/` 下最接近的现有脚本
2. 若当前新版本没有脚本，再显式执行 `python -u run.py ...`
3. 若使用了新命令，必须把完整命令写入版本文档

禁止行为：

- 没有执行命令就写结果
- 只看代码结构就推断指标
- 没跑 benchmark 就手写参数量或 latency

## 三、`long_term_forecast` 训练命令入口

### 1. 优先使用现有脚本

示例：

```bash
bash ./scripts/long_term_forecast/ETT_script/TimesNet_ETTh1.sh
```

脚本内部实际仍会调用：

```bash
python -u run.py ...
```

### 2. 显式命令模板

当没有合适脚本时，使用 `run.py` 显式执行。示例：

```bash
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96 \
  --model TimesNet \
  --data ETTh1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers 2 \
  --d_layers 1 \
  --d_model 16 \
  --d_ff 32 \
  --factor 3 \
  --top_k 5 \
  --des Exp \
  --itr 1
```

### 3. 结果落盘位置

`exp/exp_long_term_forecasting.py` 会把正式结果写到：

- `./checkpoints/<setting>/checkpoint.pth`
- `./results/<setting>/metrics.npy`
- `./results/<setting>/pred.npy`
- `./results/<setting>/true.npy`
- `./test_results/<setting>/`
- `result_long_term_forecast.txt`

其中：

- `metrics.npy` 内容顺序为：`[mae, mse, rmse, mape, mspe]`
- `result_long_term_forecast.txt` 会追加写入 `setting`、`mse`、`mae`、`dtw`

## 四、效率 benchmark 的真实入口

当前项目统一效率统计入口：

- `analysis/benchmark_model_efficiency.py`

必须通过这个脚本获取：

- `total_params`
- `trainable_params`
- `latency_ms_per_batch`
- `latency_ms_per_sample`
- `throughput_samples_per_s`

### 1. 推荐命令模板

```bash
python analysis/benchmark_model_efficiency.py \
  --task_name long_term_forecast \
  --model TimesNet \
  --model_id benchmark \
  --data ETTh1 \
  --batch_size 32 \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 16 \
  --n_heads 8 \
  --e_layers 2 \
  --d_layers 1 \
  --d_ff 32 \
  --factor 3 \
  --top_k 5 \
  --warmup_iters 30 \
  --bench_iters 200 \
  --save_json ./results/benchmark/TimesNet_ETTh1_96_96.json
```

### 2. JSON 保存规则

正式 benchmark 建议总是带：

```bash
--save_json ./results/benchmark/<version_or_setting>.json
```

这样版本文档中的参数量和速度都能回溯到真实文件。

## 五、当前主线任务的推荐执行顺序

对 `long_term_forecast`，推荐按以下顺序执行：

1. 先确定对照 benchmark 和本轮目标数据集 / horizon
2. 用真实训练命令跑正式实验
3. 从 `./results/<setting>/metrics.npy` 或 `result_long_term_forecast.txt` 读取结果
4. 用 `analysis/benchmark_model_efficiency.py` 跑效率统计
5. 把结果写回 `docs/model/<ModelFamily>/<Version>.md`

## 六、agent 反作弊约束

agent 必须遵守：

1. 训练指标只能来自真实输出文件或真实日志
2. benchmark 指标只能来自 `analysis/benchmark_model_efficiency.py`
3. 如果命令未执行成功，必须写 `blocked`，不能补写估计值
4. 如果缺数据集、缺依赖或缺脚本，必须先记录阻塞原因
5. 不能只挑单一最好点位作为版本升级依据

## 七、对比时的最低要求

至少保证：

- benchmark 和 current 使用同一任务口径
- benchmark 和 current 使用同一数据集 / horizon 范围
- benchmark 和 current 的速度对比使用同一 benchmark 配置

否则不能直接下“超越 benchmark”的结论。
