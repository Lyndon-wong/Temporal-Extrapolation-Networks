"""
DConv_v10c: 时序因果感知的渐进卷积 (Causal Progressive Convolution)
基于V8b架构，核心创新:
  1. 继承 V8b 的 CI主干 + 序列分解 + 时频交替 + 逐通道逐时步融合
  2. [新] 因果Padding: 只在左侧padding，确保时序因果性
  3. [新] 渐进膨胀策略: 浅层小膨胀率，深层大膨胀率，渐进式感受野扩展
  4. [新] 时序位置编码: 显式建模时间步的相对位置关系
Author: Lindong Wang
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp

# 渐进膨胀策略: 浅层捕捉近邻依赖，深层捕捉长程依赖
SCALES_SHALLOW_CAUSAL = [(7, 1), (7, 2), (7, 3)]
SCALES_DEEP_CAUSAL = [(15, 5), (15, 11), (31, 21)]


class TemporalPositionalEncoding(nn.Module):
    """可学习的时序位置编码"""

    def __init__(self, channels, seq_len):
        super().__init__()
        self.pos_encoding = nn.Parameter(torch.zeros(1, channels, seq_len))
        nn.init.trunc_normal_(self.pos_encoding, std=0.02)

    def forward(self, x):
        # x: (B, C, T)
        return x + self.pos_encoding


class CausalDWConv(nn.Module):
    """因果深度可分离卷积"""

    def __init__(self, channels, kernel, dilation):
        super().__init__()
        # 因果padding: 只在左侧padding
        self.padding = dilation * (kernel - 1)
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel,
                             stride=1, dilation=dilation, padding=0,
                             groups=channels)

    def forward(self, x):
        # 左侧padding (因果)
        x = F.pad(x, (self.padding, 0))
        return self.conv(x)


class CausalTimeDomainBlock(nn.Module):
    """因果多尺度DWConv Block (时域处理)"""

    def __init__(self, channels, scales, seq_len, expansion=2,
                 dropout=0.1, residual_scale=1.0):
        super().__init__()
        self.seq_len = seq_len
        self.n_scales = len(scales)
        self.residual_scale = residual_scale
        self.pre_norm = nn.LayerNorm(channels)

        # 多尺度因果DWConv分支
        self.causal_convs = nn.ModuleList()
        for k, d in scales:
            self.causal_convs.append(CausalDWConv(channels, k, d))

        # SE注意力融合
        self.se_fc = nn.Sequential(
            nn.Linear(channels * self.n_scales, self.n_scales),
            nn.Sigmoid())

        # FFN
        hidden = channels * expansion
        self.pwconv1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.pre_norm(x.transpose(1, 2)).transpose(1, 2)

        # 多尺度因果卷积分支
        branches = []
        for causal_conv in self.causal_convs:
            br = causal_conv(out)
            # 因果卷积输出长度应该等于seq_len
            if br.size(-1) != self.seq_len:
                br = br[:, :, -self.seq_len:]  # 取最后seq_len个时间步
            branches.append(br)

        # SE融合
        pooled = torch.cat([br.mean(dim=-1) for br in branches], dim=-1)
        weights = self.se_fc(pooled)
        fused = torch.zeros_like(branches[0])
        for i, br in enumerate(branches):
            w = weights[:, i].unsqueeze(-1).unsqueeze(-1)
            fused = fused + w * br

        # FFN
        out = self.pwconv1(fused)
        out = self.act(out)
        out = self.pwconv2(out)
        out = self.dropout(out)
        return residual + self.residual_scale * out


class FreqDomainBlock(nn.Module):
    """频域优先Block: 先做FFT加权，再接单尺度DWConv"""

    def __init__(self, channels, main_scale, seq_len, expansion=2,
                 dropout=0.1, residual_scale=1.0, use_causal=True):
        super().__init__()
        self.seq_len = seq_len
        self.residual_scale = residual_scale
        self.use_causal = use_causal
        self.pre_norm = nn.LayerNorm(channels)

        # 频率加权
        n_freq = seq_len // 2 + 1
        self.freq_weight = nn.Parameter(torch.ones(1, channels, n_freq))
        nn.init.trunc_normal_(self.freq_weight, mean=1.0, std=0.02)

        # 频域-时域门控
        self.gate = nn.Parameter(torch.zeros(1, channels, 1))
        nn.init.constant_(self.gate, 0.0)

        # 单尺度DWConv (可选因果)
        k, d = main_scale
        if use_causal:
            self.dw_conv = CausalDWConv(channels, k, d)
        else:
            p = d * (k - 1) // 2
            self.dw_conv = nn.Conv1d(channels, channels, kernel_size=k,
                                     stride=1, dilation=d, padding=p,
                                     groups=channels)

        hidden = channels * expansion
        self.pwconv1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.pre_norm(x.transpose(1, 2)).transpose(1, 2)

        # 频域加权
        x_freq = torch.fft.rfft(out, dim=-1)
        x_freq = x_freq * self.freq_weight
        freq_out = torch.fft.irfft(x_freq, n=self.seq_len, dim=-1)

        # 时域DWConv
        time_out = self.dw_conv(out)
        if time_out.size(-1) != self.seq_len:
            if self.use_causal:
                time_out = time_out[:, :, -self.seq_len:]
            else:
                time_out = F.interpolate(time_out, size=self.seq_len,
                                        mode='linear', align_corners=False)

        # 门控融合
        g = torch.sigmoid(self.gate)
        out = g * freq_out + (1 - g) * time_out

        out = self.pwconv1(out)
        out = self.act(out)
        out = self.pwconv2(out)
        out = self.dropout(out)
        return residual + self.residual_scale * out


class ProgressiveTemporalMapping(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        if pred_len <= seq_len * 2:
            self.stage1 = nn.Linear(seq_len, pred_len)
            self.stage2 = None
        else:
            intermediate = int(math.sqrt(seq_len * pred_len))
            intermediate = max(intermediate, seq_len)
            self.stage1 = nn.Linear(seq_len, intermediate)
            self.act = nn.GELU()
            self.stage2 = nn.Linear(intermediate, pred_len)

    def forward(self, x):
        out = self.stage1(x)
        if self.stage2 is not None:
            out = self.act(out)
            out = self.stage2(out)
        return out


class Model(nn.Module):
    """DConv_v10c: 因果渐进卷积 + 双域交替 + 逐通道逐时步融合"""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        if self.task_name in ('classification', 'anomaly_detection', 'imputation'):
            self.pred_len = configs.seq_len
        else:
            self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.use_norm = getattr(configs, 'use_norm', True)
        self.d_model = getattr(configs, 'd_model', 64)
        self.n_layers = getattr(configs, 'e_layers', 6)
        expansion = 2
        self.dropout = configs.dropout

        # 序列分解
        self.decomposition = series_decomp(configs.moving_avg)
        self.proj_seasonal_in = nn.Linear(1, self.d_model)
        self.proj_trend_in = nn.Linear(1, self.d_model)

        joint_channels = 2 * self.d_model

        # 时序位置编码
        self.pos_encoding = TemporalPositionalEncoding(joint_channels, self.seq_len)

        # 前置频率增强
        n_freq = self.seq_len // 2 + 1
        self.freq_weight_init = nn.Parameter(torch.ones(1, joint_channels, n_freq))
        self.freq_bias_init = nn.Parameter(torch.zeros(1, joint_channels, n_freq))
        nn.init.trunc_normal_(self.freq_weight_init, mean=1.0, std=0.02)

        # 交替构建Block: 因果时域→频域→因果时域→频域...
        n_shallow = self.n_layers // 2
        n_deep = self.n_layers - n_shallow
        blocks = []

        # 浅层: 交替使用CausalTimeDomain和FreqDomain
        for i in range(n_shallow):
            rs = 1.0 / math.sqrt(i + 1)
            if i % 2 == 0:
                blocks.append(CausalTimeDomainBlock(
                    joint_channels, SCALES_SHALLOW_CAUSAL, self.seq_len,
                    expansion, self.dropout, rs))
            else:
                blocks.append(FreqDomainBlock(
                    joint_channels, (7, 2), self.seq_len, expansion,
                    self.dropout, rs, use_causal=True))

        # 深层: 交替使用CausalTimeDomain和FreqDomain
        for i in range(n_deep):
            idx = n_shallow + i
            rs = 1.0 / math.sqrt(idx + 1)
            if i % 2 == 0:
                blocks.append(CausalTimeDomainBlock(
                    joint_channels, SCALES_DEEP_CAUSAL, self.seq_len,
                    expansion, self.dropout, rs))
            else:
                blocks.append(FreqDomainBlock(
                    joint_channels, (15, 11), self.seq_len, expansion,
                    self.dropout, rs, use_causal=True))

        self.blocks = nn.ModuleList(blocks)

        # 逐通道逐时步融合
        self.fusion_weight = nn.Parameter(torch.zeros(1, self.d_model, self.seq_len))
        nn.init.trunc_normal_(self.fusion_weight, std=0.02)

        # 渐进时序映射
        self.temporal_mapping = ProgressiveTemporalMapping(self.seq_len, self.pred_len)

        # 输出投影
        self.proj_out = nn.Linear(self.d_model, 1)

    def encoder(self, x_enc):
        # x_enc: (B, T, C) -> (B*C, T, 1)
        B, T, C = x_enc.shape
        x = x_enc.permute(0, 2, 1).reshape(B * C, T, 1)

        # 序列分解
        seasonal, trend = self.decomposition(x)
        s_emb = self.proj_seasonal_in(seasonal).transpose(1, 2)  # (B*C, d_model, T)
        t_emb = self.proj_trend_in(trend).transpose(1, 2)        # (B*C, d_model, T)

        # 拼接为joint通道
        joint = torch.cat([s_emb, t_emb], dim=1)  # (B*C, 2*d_model, T)

        # 添加时序位置编码
        joint = self.pos_encoding(joint)

        # 前置频率增强
        x_freq = torch.fft.rfft(joint, dim=-1)
        x_freq = x_freq * self.freq_weight_init + self.freq_bias_init
        joint = torch.fft.irfft(x_freq, n=T, dim=-1)

        # 通过交替Block栈
        for block in self.blocks:
            joint = block(joint)

        # Split回seasonal和trend
        s_out, t_out = torch.split(joint, self.d_model, dim=1)

        # 逐通道逐时步融合
        alpha = torch.sigmoid(self.fusion_weight)
        fused = alpha * s_out + (1 - alpha) * t_out  # (B*C, d_model, T)

        # 渐进时序映射
        fused = self.temporal_mapping(fused)  # (B*C, d_model, pred_len)

        # 输出投影
        fused = fused.transpose(1, 2)  # (B*C, pred_len, d_model)
        out = self.proj_out(fused)     # (B*C, pred_len, 1)

        # Reshape回 (B, pred_len, C)
        out = out.reshape(B, C, self.pred_len).permute(0, 2, 1)
        return out

    def forecast(self, x_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
            dec_out = self.encoder(x_enc)
            dec_out = dec_out * stdev + means
        else:
            dec_out = self.encoder(x_enc)
        return dec_out

    def imputation(self, x_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        return self.encoder(x_enc) * stdev + means

    def anomaly_detection(self, x_enc):
        return self.imputation(x_enc)

    def classification(self, x_enc):
        dec_out = self.encoder(x_enc)
        return self.projection(dec_out.reshape(dec_out.shape[0], -1))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            return self.forecast(x_enc)[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            return self.imputation(x_enc)
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)
        if self.task_name == 'classification':
            return self.classification(x_enc)
        return None


if __name__ == '__main__':
    from argparse import Namespace
    print("=" * 60)
    print("DConv_v10c 自检")
    print("=" * 60)
    for ds, cin in [('ECL', 321), ('weather', 21), ('ETTh1', 7)]:
        c = Namespace(task_name='long_term_forecast', seq_len=96, pred_len=96,
                      enc_in=cin, c_out=cin, moving_avg=25, dropout=0.1,
                      e_layers=6, d_model=64, use_norm=True)
        m = Model(c)
        p = sum(pp.numel() for pp in m.parameters())
        o = m(torch.randn(2, 96, cin), None, None, None)
        ok = o.shape == (2, 96, cin)
        print(f"  {ds:>8s} C={cin:>3d}: 参数={p:>8,} {list(o.shape)} {'✓' if ok else '✗'}")
    print("=" * 60)
