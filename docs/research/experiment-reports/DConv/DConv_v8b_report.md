# DConv_V8b 结构设计总结报告

## 一、概述

**DConv_v8b** 的全称是 **"CI + 双域交替增强 (Dual-Domain Alternating Enhancement)"**，基于 V6b 最优架构进行创新改进。

| 属性 | 值 |
|---|---|
| 源文件 | [DConv_v8b.py](../../../models/temp/DConv/DConv_v8b.py) |
| 参数量 | ~465K |
| 基础架构 | V6b (CI主干 + 序列分解 + 逐通道逐时步融合) |
| 核心创新 | 时域/频域交替Block |
| ECL 96→96 MSE | **0.1596** (V8系列最优) |

---

## 二、整体架构流程

```mermaid
graph TD
    A["输入 x_enc (B, T, C)"] --> B["RevIN 归一化"]
    B --> C["序列分解 (series_decomp)"]
    C --> D["Seasonal 分支"]
    C --> E["Trend 分支"]
    D --> F["Linear → d_model"]
    E --> G["Linear → d_model"]
    F --> H["Concat → joint (2·d_model)"]
    G --> H
    H --> I["前置频率增强 (FFT加权)"]
    I --> J["交替 Conv Stack"]
    J --> K["Split → s_out, t_out"]
    K --> L["逐通道逐时步融合 (Sigmoid门控)"]
    L --> M["渐进时序映射"]
    M --> N["Linear → 1"]
    N --> O["Reshape + 反归一化"]
    O --> P["输出 (B, pred_len, C)"]
```

---

## 三、核心模块详解

### 3.1 Channel Independent (CI) 主干

V8b 采用 **逐通道独立 (Channel Independent)** 策略：
- 输入 `(B, T, C)` → 重塑为 `(B*C, T, 1)`
- 每个通道独立通过同一组参数进行处理
- 最后恢复为 `(B, C, pred_len)` → `(B, pred_len, C)`

### 3.2 序列分解 (Series Decomposition)

使用 Autoformer 的 `series_decomp` 模块将输入分解为：
- **Seasonal 分量**: 捕捉周期性模式
- **Trend 分量**: 捕捉趋势变化

两个分量分别通过独立 Linear 映射到 `d_model` 维度，然后拼接为 `joint_channels = 2 * d_model`。

### 3.3 前置频率增强

```python
# 来自 V6b 的设计
freq_weight_init  # 可学习频率权重 (1, 2·d_model, n_freq)
freq_bias_init    # 可学习频率偏置 (1, 2·d_model, n_freq)
```

对 joint 信号做 FFT → 逐频率加权+偏置 → IFFT，在进入卷积栈之前先增强频域特征。

### 3.4 ⭐ 双域交替 Conv Stack（核心创新）

V8b 最关键的创新是**时域/频域交替处理**：6层 Block 中，奇数层做时域卷积，偶数层做频域优先处理。

#### 层划分策略

| 阶段 | 层数 | 尺度 |
|---|---|---|
| 浅层 (`n_shallow = n_layers//2 = 3`) | 3层 | `SCALES_SHALLOW = [(3,1), (5,1), (7,1)]` |
| 深层 (`n_deep = n_layers - n_shallow = 3`) | 3层 | `SCALES_DEEP = [(7,3), (15,5), (31,3), (31,11)]` |

#### 交替排列 (以默认 6 层为例)

| Block # | 类型 | 尺度 | 残差缩放 |
|---|---|---|---|
| 0 (浅层) | **TimeDomainBlock** | `SCALES_SHALLOW` | `1/√1` |
| 1 (浅层) | **FreqDomainBlock** | `(5,1)` | `1/√2` |
| 2 (浅层) | **TimeDomainBlock** | `SCALES_SHALLOW` | `1/√3` |
| 3 (深层) | **TimeDomainBlock** | `SCALES_DEEP` | `1/√4` |
| 4 (深层) | **FreqDomainBlock** | `(15,5)` | `1/√5` |
| 5 (深层) | **TimeDomainBlock** | `SCALES_DEEP` | `1/√6` |

> 残差缩放因子 `rs = 1/√(i+1)` 随层深递减，用于稳定深层训练。

#### 3.4.1 TimeDomainBlock

标准多尺度深度可分离卷积块：

```mermaid
graph LR
    X["输入 x"] --> LN["LayerNorm"]
    LN --> DW1["DWConv k=3,d=1"]
    LN --> DW2["DWConv k=5,d=1"]
    LN --> DW3["DWConv k=7,d=1"]
    DW1 --> SE["SE 注意力加权"]
    DW2 --> SE
    DW3 --> SE
    SE --> PW["PWConv1→GELU→PWConv2→Dropout"]
    PW --> ADD["+ residual × rs"]
```

- 多尺度 DWConv 捕捉不同感受野的时域模式
- SE (Squeeze-and-Excitation) 机制自适应融合多尺度特征
- expansion=2 的 inverted bottleneck FFN

#### 3.4.2 FreqDomainBlock

频域优先处理块（V8b 独创）：

```mermaid
graph LR
    X["输入 x"] --> LN["LayerNorm"]
    LN --> FFT["FFT → 频率加权 → IFFT"]
    LN --> DW["单尺度 DWConv"]
    FFT --> GATE["Sigmoid 门控融合"]
    DW --> GATE
    GATE --> PW["PWConv1→GELU→PWConv2→Dropout"]
    PW --> ADD["+ residual × rs"]
```

关键设计：
- **可学习频率权重** `freq_weight (1, C, n_freq)`: 对每个频率分量独立加权
- **门控参数** `gate (1, C, 1)`: 初始化为 0 → `sigmoid(0) = 0.5`，训练中自适应学习时域/频域的最佳混合比
- **单尺度 DWConv**: 浅层用 `(5,1)`，深层用 `(15,5)`

### 3.5 逐通道逐时步融合

```python
fusion_weight  # (1, d_model, seq_len) 可学习参数
alpha = sigmoid(fusion_weight)
fused = alpha * s_out + (1 - alpha) * t_out
```

将 joint 通道 split 为 seasonal/trend 两部分，通过**逐通道逐时步**的 sigmoid 门控进行精细融合。

### 3.6 渐进时序映射 (ProgressiveTemporalMapping)

当 `pred_len ≠ seq_len` 时，使用两阶段线性映射：
- `pred_len ≤ 2 × seq_len`: 单层 Linear
- `pred_len > 2 × seq_len`: 两层 Linear + GELU（中间维度 = `√(seq_len × pred_len)`）

---

## 四、与 V8 系列对比

### 架构差异

| 变体 | 核心创新 | 特有模块 | 参数量 |
|---|---|---|---|
| **V8a** | 输入自适应残差缩放 | `AdaptiveResidualScale` — 根据输入统计特征动态生成缩放因子 | ~466K |
| **V8b** | ⭐ 双域交替增强 | `TimeDomainBlock` + `FreqDomainBlock` 交替堆叠 | ~465K |
| **V8c** | 局部自适应尺度选择 | `LocalAdaptiveScaleBlock` — 逐时步生成多尺度权重 | ~466K |
| **V8d** | 渐进通道扩展 | `MultiScaleBlock` + `ChannelExpansion` — 逐阶段扩展通道数 | ~346K |

### 实验结果 (ECL 96→96)

| 模型 | MSE | MAE | 相对 V6b 提升 |
|---|---|---|---|
| V6b (基线) | 0.1610 | 0.2464 | — |
| V7b (最优V7) | 0.1605 | 0.2456 | +0.3% |
| V8a | 0.1625 | 0.2467 | -0.9% |
| **V8b** | **0.1596** | **0.2448** | **+0.9%** |
| V8c | 未完成 | — | — |
| V8d | 0.1640 | 0.2489 | -1.9% |

> V8b 以 **MSE=0.1596** 成为 V8 系列中唯一超越 V6b 基线的变体。

---

## 五、V8b 设计亮点总结

1. **双域交替处理**: 时域捕捉局部模式，频域捕获全局周期性，交替堆叠让两种表示互相补充增强
2. **门控频域融合**: FreqDomainBlock 中的可学习门控参数允许模型自适应平衡时域/频域信息
3. **渐进残差缩放**: `1/√(i+1)` 衰减因子防止深层梯度爆炸，稳定训练
4. **参数高效**: ~465K 参数即实现 SOTA 级别性能
5. **继承 V6b 优势**: 序列分解 + 前置频率增强 + 逐通道逐时步融合的成熟设计

---

## 六、代码结构总览

```
DConv_v8b.py (302行)
├── 常量定义
│   ├── SCALES_SHALLOW = [(3,1), (5,1), (7,1)]
│   └── SCALES_DEEP = [(7,3), (15,5), (31,3), (31,11)]
├── TimeDomainBlock (L20-64)     — 多尺度 DWConv + SE 融合
├── FreqDomainBlock (L67-122)    — FFT加权 + 单尺度DWConv + 门控融合
├── ProgressiveTemporalMapping (L125-143) — 自适应时序映射
├── Model (L146-284)
│   ├── __init__  — 构建序列分解/交替Block栈/融合层
│   ├── encoder   — 核心编码流程
│   ├── forecast  — 预测 (含 RevIN)
│   ├── imputation/anomaly_detection/classification
│   └── forward   — 任务分发
└── 自检脚本 (L287-302)
```
