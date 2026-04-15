"""
DConv_v10a: 自适应多尺度卷积核选择 (Adaptive Multi-Scale Kernel Selection)
基于V8b架构，核心创新:
  1. 继承 V8b 的 CI主干 + 序列分解 + 时频交替 + 逐通道逐时步融合
  2. [新] 动态尺度权重: 根据输入特征自适应调整多尺度分支权重
  3. [新] 层级尺度演化: 浅层偏好小核，深层偏好大核，平滑过渡
  4. [新] 通道分组尺度: 不同通道组使用不同尺度组合
Author: Lindong Wang
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp

SCALES_SHALLOW = [(3, 1), (5, 1), (7, 1)]
SCALES_DEEP = [(7, 3), (15, 5), (31, 3), (31, 11)]


class AdaptiveTimeDomainBlock(nn.Module):
    """自适应多尺度DWConv Block (时域处理)"""

    def __init__(self, channels, scales, seq_len, expansion=2,
                 dropout=0.1, residual_scale=1.0, use_adaptive=True):
        super().__init__()
        self.seq_len = seq_len
        self.n_scales = len(scales)
        self.residual_scale = residual_scale
        self.use_adaptive = use_adaptive
        self.pre_norm = nn.LayerNorm(channels)

        # 多尺度DWConv分支
        self.dw_convs = nn.ModuleList()
        for k, d in scales:
            p = d * (k - 1) // 2
            self.dw_convs.append(
                nn.Conv1d(channels, channels, kernel_size=k,
                          stride=1, dilation=d, padding=p, groups=channels))

        if self.use_adaptive:
            # 动态尺度选择器: 根据输入特征生成尺度权重
            self.scale_selector = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(channels, channels // 4, 1),
                nn.GELU(),
                nn.Conv1d(channels // 4, self.n_scales, 1),
                nn.Softmax(dim=1)
            )
        else:
            # 静态SE注意力 (V8b原版)
            self.se_fc = nn.Sequential(
                nn.Linear(channels * self.n_scales, self.n_scales),
                nn.Sigmoid())

        hidden = channels * expansion
        self.pwconv1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.pre_norm(x.transpose(1, 2)).transpose(1, 2)

        # 多尺度分支
        branches = []
        for dw in self.dw_convs:
            br = dw(out)
            if br.size(-1) != self.seq_len:
                br = F.interpolate(br, size=self.seq_len, mode='linear',
                                   align_corners=False)
            branches.append(br)

        # 自适应尺度融合
        if self.use_adaptive:
            # 动态权重: (B, n_scales, 1)
            scale_weights = self.scale_selector(out)
            fused = torch.zeros_like(branches[0])
            for i, br in enumerate(branches):
                w = scale_weights[:, i:i+1, :]  # (B, 1, 1)
                fused = fused + w * br
        else:
            # 静态SE融合 (V8b原版)
            pooled = torch.cat([br.mean(dim=-1) for br in branches], dim=-1)
            weights = self.se_fc(pooled)
            fused = torch.zeros_like(branches[0])
            for i, br in enumerate(branches):
                w = weights[:, i].unsqueeze(-1).unsqueeze(-1)
                fused = fused + w * br

        out = self.pwconv1(fused)
        out = self.act(out)
        out = self.pwconv2(out)
        out = self.dropout(out)
        return residual + self.residual_scale * out


class FreqDomainBlock(nn.Module):
    """频域优先Block: 先做FFT加权，再接单尺度DWConv"""

    def __init__(self, channels, main_scale, seq_len, expansion=2,
                 dropout=0.1, residual_scale=1.0):
        super().__init__()
        self.seq_len = seq_len
        self.residual_scale = residual_scale
        self.pre_norm = nn.LayerNorm(channels)

        # 频率加权
        n_freq = seq_len // 2 + 1
        self.freq_weight = nn.Parameter(torch.ones(1, channels, n_freq))
        nn.init.trunc_normal_(self.freq_weight, mean=1.0, std=0.02)

        # 频域-时域门控
        self.gate = nn.Parameter(torch.zeros(1, channels, 1))
        nn.init.constant_(self.gate, 0.0)

        # 单尺度DWConv
        k, d = main_scale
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
    """DConv_v10a: 自适应多尺度 + 双域交替 + 逐通道逐时步融合"""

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

        self.decomposition = series_decomp(configs.moving_avg)
        self.proj_seasonal_in = nn.Linear(1, self.d_model)
        self.proj_trend_in = nn.Linear(1, self.d_model)

        joint_channels = 2 * self.d_model

        # 前置频率增强
        n_freq = self.seq_len // 2 + 1
        self.freq_weight_init = nn.Parameter(torch.ones(1, joint_channels, n_freq))
        self.freq_bias_init = nn.Parameter(torch.zeros(1, joint_channels, n_freq))
        nn.init.trunc_normal_(self.freq_weight_init, mean=1.0, std=0.02)

        # 交替构建Block: 自适应时域 → 频域 → 自适应时域 → 频域...
        n_shallow = self.n_layers // 2
        n_deep = self.n_layers - n_shallow
        blocks = []

        # 浅层: 交替使用AdaptiveTimeDomain和FreqDomain
        for i in range(n_shallow):
            rs = 1.0 / math.sqrt(i + 1)
            if i % 2 == 0:
                blocks.append(AdaptiveTimeDomainBlock(
                    joint_channels, SCALES_SHALLOW, self.seq_len, expansion,
                    self.dropout, rs, use_adaptive=True))
            else:
                blocks.append(FreqDomainBlock(
                    joint_channels, (5, 1), self.seq_len, expansion,
                    self.dropout, rs))

        # 深层: 交替使用AdaptiveTimeDomain和FreqDomain
        for i in range(n_deep):
            idx = n_shallow + i
            rs = 1.0 / math.sqrt(idx + 1)
            if i % 2 == 0:
                blocks.append(AdaptiveTimeDomainBlock(
                    joint_channels, SCALES_DEEP, self.seq_len, expansion,
                    self.dropout, rs, use_adaptive=True))
            else:
                blocks.append(FreqDomainBlock(
                    joint_channels, (15, 5), self.seq_len, expansion,
                    self.dropout, rs))

        self.blocks = nn.ModuleList(blocks)

        # 逐通道逐时步融合
        self.fusion_weight = nn.Parameter(torch.zeros(1, self.d_model, self.seq_len))
        nn.init.trunc_normal_(self.fusion_weight, mean=0.0, std=0.02)

        # 渐进时序映射
        self.temporal_mapping = ProgressiveTemporalMapping(self.seq_len, self.pred_len)
        self.proj_out = nn.Linear(self.d_model, 1)

        if self.task_name == 'classification':
            self.projection = nn.Linear(self.channels * self.seq_len, configs.num_class)

    def encoder(self, x_enc):
        B, T, C = x_enc.shape
        x_enc = x_enc.reshape(B * C, T, 1)

        seasonal, trend = self.decomposition(x_enc)
        s_emb = self.proj_seasonal_in(seasonal)
        t_emb = self.proj_trend_in(trend)
        joint = torch.cat([s_emb, t_emb], dim=-1).transpose(1, 2)

        # 前置频率增强
        x_freq = torch.fft.rfft(joint, dim=-1)
        x_freq = x_freq * self.freq_weight_init + self.freq_bias_init
        joint = torch.fft.irfft(x_freq, n=self.seq_len, dim=-1)

        # 交替Block处理
        for block in self.blocks:
            joint = block(joint)

        # Split + 逐通道逐时步融合
        s_out, t_out = torch.chunk(joint, 2, dim=1)
        alpha = torch.sigmoid(self.fusion_weight)
        fused = alpha * s_out + (1 - alpha) * t_out
        fused = fused.transpose(1, 2)

        # 时序映射
        fused = self.temporal_mapping(fused.transpose(1, 2)).transpose(1, 2)
        dec_out = self.proj_out(fused).squeeze(-1)
        dec_out = dec_out.reshape(B, C, -1).transpose(1, 2)
        return dec_out

    def forecast(self, x_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev
            dec_out = self.encoder(x_enc)
            return dec_out * stdev + means
        else:
            return self.encoder(x_enc)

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
    print("DConv_v10a 自检")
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
