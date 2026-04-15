"""
DConv_v10b: 深度可分离卷积的通道交互增强 (Channel Interaction Enhancement)
基于V8b架构，核心创新:
  1. 继承 V8b 的 CI主干 + 序列分解 + 时频交替 + 逐通道逐时步融合
  2. [新] 分组通道混洗: 在DWConv后插入Channel Shuffle促进跨组信息交换
  3. [新] 轻量通道注意力: 动态调整通道重要性
  4. [新] 跨层通道连接: 浅层特征直接参与深层决策
Author: Lindong Wang
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Autoformer_EncDec import series_decomp

SCALES_SHALLOW = [(3, 1), (5, 1), (7, 1)]
SCALES_DEEP = [(7, 3), (15, 5), (31, 3), (31, 11)]


class ChannelShuffle(nn.Module):
    """通道混洗模块"""
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        # x: (B, C, T)
        B, C, T = x.shape
        channels_per_group = C // self.groups

        # reshape: (B, groups, channels_per_group, T)
        x = x.view(B, self.groups, channels_per_group, T)

        # transpose: (B, channels_per_group, groups, T)
        x = x.transpose(1, 2).contiguous()

        # flatten: (B, C, T)
        x = x.view(B, C, T)
        return x


class EnhancedDWConv(nn.Module):
    """增强的深度可分离卷积: DWConv + Channel Shuffle + Channel Attention"""

    def __init__(self, channels, kernel, dilation, seq_len, groups=8):
        super().__init__()
        self.seq_len = seq_len

        # 深度可分离卷积
        p = dilation * (kernel - 1) // 2
        self.dw_conv = nn.Conv1d(channels, channels, kernel_size=kernel,
                                 stride=1, dilation=dilation, padding=p,
                                 groups=channels)

        # 通道混洗 (促进跨组信息交换)
        self.channel_shuffle = ChannelShuffle(groups)

        # 轻量通道注意力
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # DWConv
        out = self.dw_conv(x)
        if out.size(-1) != self.seq_len:
            out = F.interpolate(out, size=self.seq_len, mode='linear',
                               align_corners=False)

        # Channel Shuffle
        out = self.channel_shuffle(out)

        # Channel Attention
        attn = self.channel_attn(out)
        out = out * attn

        return out


class EnhancedTimeDomainBlock(nn.Module):
    """增强的多尺度DWConv Block (带通道交互)"""

    def __init__(self, channels, scales, seq_len, expansion=2,
                 dropout=0.1, residual_scale=1.0, groups=8):
        super().__init__()
        self.seq_len = seq_len
        self.n_scales = len(scales)
        self.residual_scale = residual_scale
        self.pre_norm = nn.LayerNorm(channels)

        # 多尺度增强DWConv分支
        self.enhanced_convs = nn.ModuleList()
        for k, d in scales:
            self.enhanced_convs.append(
                EnhancedDWConv(channels, k, d, seq_len, groups))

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

        # 多尺度增强卷积分支
        branches = []
        for enhanced_conv in self.enhanced_convs:
            br = enhanced_conv(out)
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
    """DConv_v10b: 通道交互增强 + 双域交替 + 逐通道逐时步融合"""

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

        # 通道分组数 (用于Channel Shuffle)
        self.groups = getattr(configs, 'channel_groups', 8)

        # 序列分解
        self.decomposition = series_decomp(configs.moving_avg)
        self.proj_seasonal_in = nn.Linear(1, self.d_model)
        self.proj_trend_in = nn.Linear(1, self.d_model)

        joint_channels = 2 * self.d_model

        # 前置频率增强
        n_freq = self.seq_len // 2 + 1
        self.freq_weight_init = nn.Parameter(torch.ones(1, joint_channels, n_freq))
        self.freq_bias_init = nn.Parameter(torch.zeros(1, joint_channels, n_freq))
        nn.init.trunc_normal_(self.freq_weight_init, mean=1.0, std=0.02)

        # 交替构建Block: 时域(增强)→频域→时域(增强)→频域...
        n_shallow = self.n_layers // 2
        n_deep = self.n_layers - n_shallow
        blocks = []

        # 用于跨层连接的特征存储
        self.skip_connections = []

        # 浅层
        for i in range(n_shallow):
            rs = 1.0 / math.sqrt(i + 1)
            if i % 2 == 0:
                blocks.append(EnhancedTimeDomainBlock(
                    joint_channels, SCALES_SHALLOW, self.seq_len, expansion,
                    self.dropout, rs, self.groups))
            else:
                blocks.append(FreqDomainBlock(
                    joint_channels, (5, 1), self.seq_len, expansion,
                    self.dropout, rs))

        # 深层
        for i in range(n_deep):
            idx = n_shallow + i
            rs = 1.0 / math.sqrt(idx + 1)
            if i % 2 == 0:
                blocks.append(EnhancedTimeDomainBlock(
                    joint_channels, SCALES_DEEP, self.seq_len, expansion,
                    self.dropout, rs, self.groups))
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

        # 输出投影
        self.proj_out = nn.Linear(self.d_model, 1)

        if self.task_name == 'classification':
            self.projection = nn.Linear(self.channels * self.seq_len, configs.num_class)

    def encoder(self, x_enc):
        # x_enc: (B*C, T, 1)
        B_C, T, _ = x_enc.shape

        # 序列分解
        seasonal, trend = self.decomposition(x_enc)
        s_emb = self.proj_seasonal_in(seasonal)  # (B*C, T, d_model)
        t_emb = self.proj_trend_in(trend)        # (B*C, T, d_model)

        # 拼接为joint通道
        joint = torch.cat([s_emb, t_emb], dim=-1)  # (B*C, T, 2*d_model)
        joint = joint.transpose(1, 2)              # (B*C, 2*d_model, T)

        # 前置频率增强
        x_freq = torch.fft.rfft(joint, dim=-1)
        x_freq = x_freq * self.freq_weight_init + self.freq_bias_init
        joint = torch.fft.irfft(x_freq, n=self.seq_len, dim=-1)

        # 交替Block处理
        for block in self.blocks:
            joint = block(joint)

        # Split回seasonal和trend
        joint = joint.transpose(1, 2)  # (B*C, T, 2*d_model)
        s_out, t_out = torch.split(joint, self.d_model, dim=-1)

        # 逐通道逐时步融合
        s_out = s_out.transpose(1, 2)  # (B*C, d_model, T)
        t_out = t_out.transpose(1, 2)  # (B*C, d_model, T)
        alpha = torch.sigmoid(self.fusion_weight)
        fused = alpha * s_out + (1 - alpha) * t_out
        fused = fused.transpose(1, 2)  # (B*C, T, d_model)

        # 渐进时序映射
        fused = self.temporal_mapping(fused.transpose(1, 2)).transpose(1, 2)

        # 输出投影
        dec_out = self.proj_out(fused)  # (B*C, pred_len, 1)
        return dec_out

    def forecast(self, x_enc):
        # x_enc: (B, T, C)
        B, T, C = x_enc.shape

        # RevIN归一化
        if self.use_norm:
            means = x_enc.mean(dim=1, keepdim=True)
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc = x_enc / stdev

        # CI: 逐通道独立处理
        x_enc = x_enc.permute(0, 2, 1).reshape(B * C, T, 1)  # (B*C, T, 1)
        dec_out = self.encoder(x_enc)  # (B*C, pred_len, 1)
        dec_out = dec_out.reshape(B, C, self.pred_len).permute(0, 2, 1)  # (B, pred_len, C)

        # RevIN反归一化
        if self.use_norm:
            dec_out = dec_out * stdev + means

        return dec_out

    def imputation(self, x_enc):
        means = x_enc.mean(dim=1, keepdim=True)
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
    print("DConv_v10b 自检")
    print("=" * 60)
    for ds, cin in [('ECL', 321), ('weather', 21), ('ETTh1', 7)]:
        c = Namespace(task_name='long_term_forecast', seq_len=96, pred_len=96,
                      enc_in=cin, c_out=cin, moving_avg=25, dropout=0.1,
                      e_layers=6, d_model=64, use_norm=True, channel_groups=8)
        m = Model(c)
        p = sum(pp.numel() for pp in m.parameters())
        o = m(torch.randn(2, 96, cin), None, None, None)
        ok = o.shape == (2, 96, cin)
        print(f"  {ds:>8s} C={cin:>3d}: 参数={p:>8,} {list(o.shape)} {'✓' if ok else '✗'}")
    print("=" * 60)
