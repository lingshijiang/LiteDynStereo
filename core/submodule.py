import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.fft as fft
import torch.nn.functional as F
import math
from torch import Tensor
import torch.nn.functional as F
import logging
class AttentionConvolution(nn.Module):
    def __init__(self, in_channels, kernel_size=3, reduction=16):
        """
        注意力卷积模块
        :param in_channels: 输入通道数，输出通道数与输入通道数一致
        :param kernel_size: 卷积核大小
        :param reduction: 通道压缩比例
        """
        super(AttentionConvolution, self).__init__()

        # 卷积保持通道数不变
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=kernel_size // 2)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),  # 降维
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),  # 恢复维度
            nn.Sigmoid()  # 激活
        )

    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图
        :return: 注意力卷积后的输出特征图
        """
        # 标准卷积输出
        conv_out = self.conv(x)
        # 生成注意力权重
        attention_weights = self.attention(x)
        # 加权卷积输出
        output = conv_out * attention_weights
        return output
def _choose_gn_groups(C: int) -> int:
    for g in [32, 16, 8, 4, 2, 1]:
        if C % g == 0:
            return g
    return 1


# ==============================
# 基础块: CLC (Conv-LeakyReLU-Conv)
# ==============================
class CLC(nn.Module):
    """
    CLCk: Conv k×k -> LeakyReLU -> Conv k×k
    """
    def __init__(self, in_ch, out_ch=None, k=3, negative_slope=0.1):
        super().__init__()
        if out_ch is None:
            out_ch = in_ch
        p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=k, padding=p, bias=False),
        )

    def forward(self, x):
        return self.net(x)


# ==============================
# 轻量上采样块: DNRU
# ==============================
class DNRU(nn.Module):
    """
    DNRU: 深度可分离卷积 3×3 + GroupNorm + ReLU + 可选上采样
    """
    def __init__(self, channels, up_scale=1):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.gn = nn.GroupNorm(_choose_gn_groups(channels), channels)
        self.relu = nn.ReLU(inplace=True)
        self.up_scale = up_scale

    def forward(self, x):
        x = self.dwconv(x)
        x = self.gn(x)
        x = self.relu(x)
        if self.up_scale and self.up_scale != 1:
            x = F.interpolate(x, scale_factor=self.up_scale, mode="bilinear", align_corners=False)
        return x


# ==============================
# 通道向量 <-> 2D 网格 (用于 2D FFT)
# ==============================
def vector_to_grid(x_vec):
    """
    x_vec: (B, C, 1, 1) -> (B, 1, Hc, Wc), 同时返回 (Hc, Wc, C, pad)
    使 C 尽量铺成接近方形的网格以做 2D FFT
    """
    B, C, _, _ = x_vec.shape
    Hc = int(math.floor(math.sqrt(C)))
    Wc = int(math.ceil(C / Hc))
    pad = Hc * Wc - C
    if pad > 0:
        x_vec = F.pad(x_vec.view(B, C), (0, pad))  # 在通道描述末尾补零
        C_ = C + pad
    else:
        x_vec = x_vec.view(B, C)
        C_ = C
    grid = x_vec.view(B, 1, Hc, Wc)
    return grid, (Hc, Wc, C, pad)


def grid_to_vector(grid, meta):
    """
    grid: (B, 1, Hc, Wc) -> (B, C, 1, 1)
    """
    Hc, Wc, C, pad = meta
    B = grid.size(0)
    vec = grid.view(B, Hc * Wc)
    if pad > 0:
        vec = vec[:, :C]
    return vec.view(B, C, 1, 1)


# ==============================
# 频率半径网格 (0~1 归一化)
# ==============================
def normalized_freq_radius(h, w, device=None, dtype=None):
    """
    生成频率半径 r \in [0,1]，基于 torch.fft.fftfreq
    r = sqrt(fx^2 + fy^2) / r_max
    """
    fy = torch.fft.fftfreq(h, d=1.0).to(device=device, dtype=dtype)  # [-0.5,0.5) 尺度
    fx = torch.fft.fftfreq(w, d=1.0).to(device=device, dtype=dtype)
    fy, fx = torch.meshgrid(fy, fx, indexing="ij")
    r = torch.sqrt(fx * fx + fy * fy)
    # 最大半径（Nyquist 对角）
    r_max = math.sqrt((0.5 ** 2) * 2.0)
    r = (r / r_max).clamp(0, 1)
    return r  # [H, W]


# ==============================
# ECA: 高效通道注意力（轻量1D卷积）
# ==============================
class ECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)

    def forward(self, x):
        # x: [B,C,H,W] -> [B,C,1,1] -> [B,1,C]
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(1, 2)  # [B, C, 1] -> [B,1,C]
        y = self.conv1d(y).transpose(1, 2).unsqueeze(-1)             # [B,1,C] -> [B,C,1,1]
        return torch.sigmoid(y)


# ================================================
# FG-RCA: Fourier-Gated Residual Channel Attention
# ================================================
class FG_RCA(nn.Module):
    """
    🧠 模块名称：FG-RCA —— Fourier-Gated Residual Channel Attention
    设计要点：
    - Step1: GAP 得到通道描述向量
    - Step2: 向量 -> 2D 网格，做 FFT 分离振幅/相位
    - Step3: 对振幅/相位做非线性调制，并通过【频率门控】加强高频
    - Step4: IFFT -> 通道权重（Sigmoid）
    - Step5: 与 ECA 通道注意力融合，残差叠加；可选 DNRU 上采样
    """
    def __init__(
        self,
        channels: int,
        up_scale: int = 1,
        negative_slope: float = 0.1,
        eca_ksize: int = 3,
        freq_gate_init_t: float = 0.35,
        freq_gate_init_s: float = 8.0,
    ):
        super().__init__()
        self.channels = channels

        # 空间域轻量前处理（可学习更精细的低频/纹理前置特征）
        self.spatial_pre = CLC(channels, channels, k=3, negative_slope=negative_slope)

        # 频域 振幅/相位 轻量非线性映射
        act = nn.GELU()
        self.amp_mlp = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
            act,
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
        )
        self.pha_mlp = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
            act,
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
        )

        # 频率门控参数：阈值 t 与陡峭度 s（Sigmoid 门），以及高/低频整体缩放
        self.freq_t = nn.Parameter(torch.tensor(freq_gate_init_t, dtype=torch.float32))
        self.freq_s = nn.Parameter(torch.tensor(freq_gate_init_s, dtype=torch.float32))
        self.hi_gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))  # 高频整体增益
        self.lo_gain = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))  # 低频整体增益
        self.phs_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))  # 相位调制幅度

        # ECA 通道注意力
        self.eca = ECA(channels, k_size=eca_ksize)

        # 融合权重（可学习在频域与ECA之间的权衡）
        self.mix_alpha = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))  # in [0,1] 约束用 sigmoid
        self.mix_beta = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))   # 额外尺度

        # 轻量后处理 + 可选上采样
        self.post = DNRU(channels, up_scale=up_scale)

    @staticmethod
    def _sigm(x):
        return torch.sigmoid(x)

    def _freq_gate(self, h, w, device, dtype):
        """
        基于半径频率 r 得到门控:
        gate = sigmoid( s * (r - t) )
        -> 高频区域 gate ~ 1，低频区域 gate ~ 0
        最终频域缩放: lo_gain*(1-gate) + hi_gain*gate
        """
        r = normalized_freq_radius(h, w, device=device, dtype=dtype)  # [H,W]
        gate = torch.sigmoid(self.freq_s * (r - self.freq_t))         # [H,W]
        scale = self.lo_gain * (1.0 - gate) + self.hi_gain * gate
        return gate, scale  # 两种形式: gate 用于调制相位，scale 用于调制振幅

    def forward(self, x):
        """
        x: [B,C,H,W] -> 输出同形状
        """
        B, C, H, W = x.shape
        assert C == self.channels, "channels mismatch"

        # 空间域预处理
        feat = self.spatial_pre(x)  # [B,C,H,W]

        # Step1: GAP -> 通道描述向量
        chan_desc = F.adaptive_avg_pool2d(feat, 1)  # [B,C,1,1]

        # Step2: 向量->网格，FFT 分离振幅/相位
        grid, meta = vector_to_grid(chan_desc)                          # [B,1,Hc,Wc]
        spec = torch.fft.fft2(grid.float())                                     # complex [B,1,Hc,Wc]
        amp = torch.abs(spec)                                           # [B,1,Hc,Wc]
        pha = torch.angle(spec)                                         # [B,1,Hc,Wc]
        # 提取高频和低频成分 (根据频率门控)
        h_grid, w_grid = spec.shape[-2], spec.shape[-1]
        gate, _ = self._freq_gate(h_grid, w_grid, grid.device, grid.dtype) # [Hc, Wc]
        
        # 保存用于可视化的字典
        self.freq_vis = {
            'amplitude': amp.detach(),
            'phase': pha.detach(),
            'high_freq': (amp * gate).detach(),      # 被门控选中的高频部分
            'low_freq': (amp * (1 - gate)).detach()  # 被门控过滤的低频部分
        }
        # 频率门控 (依据网格大小计算)
        _, Hc, Wc = spec.shape[1], spec.shape[2], spec.shape[3]
        gate, scale = self._freq_gate(Hc, Wc, grid.device, grid.dtype)  # [Hc,Wc]

        # Step3: 振幅/相位非线性 + 频域门控
        # 振幅放大: amp' = amp * (1 + amp_mlp(amp)) * scale
        amp_adj = amp * (1.0 + self.amp_mlp(amp)) * scale.unsqueeze(0).unsqueeze(0)
        # 相位微调: pha' = pha + phs_scale * gate * tanh(pha_mlp(pha))
        pha_adj = pha + self.phs_scale * gate.unsqueeze(0).unsqueeze(0) * torch.tanh(self.pha_mlp(pha))

        # Step4: 频谱重建 -> IFFT -> 通道权重
        spec_new = torch.polar(amp_adj, pha_adj)                        # complex
        grid_ifft = torch.fft.ifft2(spec_new).real                      # [B,1,Hc,Wc]
        weight_vec = grid_to_vector(grid_ifft, meta)                    # [B,C,1,1]
        w_freq = torch.sigmoid(weight_vec)                              # 频域得到的通道权重

        # ECA 通道注意力
        w_eca = self.eca(feat)                                          # [B,C,1,1]

        # Step5: 融合与残差
        alpha = torch.sigmoid(self.mix_alpha)                            # [0,1]
        w = self._sigm(self.mix_beta) * (alpha * w_freq + (1 - alpha) * w_eca)
        y = feat * w                                                    # 通道注意力作用
        out = y + x                                                     # 残差

        # 轻量后处理（可选上采样）
        out = self.post(out)
        return out
# =========================================
# DW-GCA: Directional Wavelet Gated Cross-band Attention
# 方向性小波门控跨子带注意力（CVPR风格命名）
# 在原始 WaveletAttention 基础上加入：
# 1) 子带方向性门控（为 LH/HL/HH 单独学习门）
# 2) 跨子带注意力（在每个空间位置上，学习3个子带的加权分配）
# 3) 可学习子带再分配（将融合特征按通道再映射回 LH/HL/HH 以便 IDWT）
# 4) 混合通道注意力（SE + Softmax 归一化）与可学习残差融合
# =========================================

# =========================
# 构造 Daubechies-1 (Haar) 小波核
# =========================
def build_wavelet_kernels(device=None, dtype=torch.float32):
    """
    返回 2x2 的四个 2D 分析核：LL, LH, HL, HH
    对于 Db1 (Haar)：h0=[1/sqrt2, 1/sqrt2], h1=[-1/sqrt2, 1/sqrt2]
    2D 核是外积：h_row^T * h_col
    """
    s = 1.0 / math.sqrt(2.0)
    h0 = torch.tensor([s, s], dtype=dtype, device=device)      # 低通
    h1 = torch.tensor([-s, s], dtype=dtype, device=device)     # 高频
    # 外积得到 2x2 核
    LL = torch.ger(h0, h0)  # 低-低
    LH = torch.ger(h0, h1)  # 低-高（垂直边更敏感）
    HL = torch.ger(h1, h0)  # 高-低（水平边更敏感）
    HH = torch.ger(h1, h1)  # 高-高（对角边/角点）
    # 形状统一为 (4,1,2,2) 方便后续扩展到 groups=C
    filt = torch.stack([LL, LH, HL, HH], dim=0).unsqueeze(1)
    return filt  # (4,1,2,2)


class SE(nn.Module):
    """
    轻量通道注意力（Squeeze-Excitation风格）
    - 使用 GAP 降维 -> 两层1x1线性 -> Sigmoid
    - 用于与 Softmax 通道归一化互补：SE 强调“绝对重要性”，Softmax 强调“相对分配”
    """
    def __init__(self, channels, r=8):
        super().__init__()
        hidden = max(channels // r, 4)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x):
        # x: [B,C,H,W]
        z = F.adaptive_avg_pool2d(x, 1)         # [B,C,1,1]
        z = F.relu(self.fc1(z), inplace=True)
        z = torch.sigmoid(self.fc2(z))          # [B,C,1,1]
        return z


class DW_GCA(nn.Module):
    """
    DW-GCA：方向性小波门控跨子带注意力
    总流程：
    1) DWT: X -> (LH, HL, HH, LL)
    2) 高频软阈值（可学习阈值，按通道缩放到每个子带的能量尺度）
    3) 方向性门控：为 LH/HL/HH 学习到通道级别的 gate（Sigmoid）
    4) 跨子带注意力（Cross-band Attention）：
       - 将 LH/HL/HH reshape 为 [B,C,3,h,w]，对 dim=2 做 softmax，得到逐像素的子带权重
       - 对三个子带进行加权和，得到融合高频 H_mix（强调当前像素更重要的方向）
    5) 可学习子带再分配：
       - 对每个通道学习 w_LH, w_HL, w_HH（softmax到3个），将 H_mix 再分配回 LH2/HL2/HH2 以便 IDWT
    6) IDWT：用 (LH2, HL2, HH2, LL) 重建 X_re
    7) 通道注意力（SE） + Softmax 通道归一化 的混合权重
    8) 残差融合： out = x * w_softmax + gamma * X_re * w_se
       gamma 为可学习标量，控制重建分支对最终输出的贡献
    """
    def __init__(self, channels, use_fc=True, se_ratio=8):
        super().__init__()
        self.channels = channels
        self.use_fc = use_fc

        # ---------- 高频软阈值参数（3个子带 * C） ----------
        # 用 Sigmoid 将其约束到 [0,1]，再自适应缩放到子带的均值幅度
        self.theta = nn.Parameter(torch.zeros(3, channels, 1, 1))

        # ---------- 方向性门控（3个子带 * C），Sigmoid ----------
        # 用于在阈值后对不同方向的响应进行通道级再加权
        self.dir_gate = nn.Parameter(torch.zeros(3, channels, 1, 1))

        # ---------- 可选的 FC（对 GAP 后的通道向量做线性变换，便于Softmax通道归一化前的可学习投影） ----------
        if use_fc:
            self.fc = nn.Linear(channels, channels, bias=True)

        # ---------- 可学习的子带再分配系数（C x 3），用于将融合后的 H_mix 映射回 LH/HL/HH ----------
        # 用 softmax 保证三者之和为1，提高可解释性与稳定性
        self.sub_redistribute = nn.Parameter(torch.zeros(channels, 3))  # 初始化为0，softmax后约等于均分

        # ---------- 通道注意力（SE） ----------
        self.se = SE(channels, r=se_ratio)

        # ---------- 可学习残差系数 ----------
        self.gamma = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # ---------- 小波核（注册为 buffer，不参与训练） ----------
        filt = build_wavelet_kernels()
        self.register_buffer("w_analysis", filt)   # (4,1,2,2)
        self.register_buffer("w_synthesis", filt)  # Haar 正交：合成=分析

    # ---------- DWT 与 IDWT ----------
    def dwt(self, x):
        """
        x: (B,C,H,W)
        返回：LH, HL, HH, LL
        """
        B, C, H, W = x.shape

        # 填充到偶数尺寸，保证stride=2整除（避免边界丢失）
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

        # 组卷积：每个通道使用同一组 4 个滤波器
        weight = self.w_analysis.repeat(C, 1, 1, 1)  # (4C,1,2,2)
        y = F.conv2d(x, weight=weight, bias=None, stride=2, padding=0, groups=C)  # (B,4C,H/2,W/2)

        # 按子带拆分： [LL, LH, HL, HH] 顺序与上面 build 函数保持一致
        y = y.view(B, C, 4, y.size(-2), y.size(-1)).contiguous()
        LL = y[:, :, 0]  # (B,C,h,w)
        LH = y[:, :, 1]
        HL = y[:, :, 2]
        HH = y[:, :, 3]
        return LH, HL, HH, LL

    def idwt(self, LH, HL, HH, LL):
        """
        逆变换：将四个子带重建为 (B,C,H,W)
        """
        B, C, h, w = LL.shape
        # 将 4 个子带 stack 回 (B,4C,h,w)
        y = torch.stack([LL, LH, HL, HH], dim=2).view(B, 4 * C, h, w)

        # 反卷积作为合成滤波器，stride=2
        weight = self.w_synthesis.repeat(C, 1, 1, 1)  # (4C,1,2,2)
        x_rec = F.conv_transpose2d(y, weight=weight, bias=None, stride=2, padding=0, groups=C)
        return x_rec

    # ---------- 高频软阈值 ----------
    @staticmethod
    def soft_threshold(x, thr):
        # 经典 soft-shrinkage： sign(x) * relu(|x| - thr)
        return torch.sign(x) * F.relu(torch.abs(x) - thr)

    def forward(self, x):
        """
        x: [B,C,H,W]
        输出：与输入同形状 [B,C,H,W]
        """
        B, C, H, W = x.shape

        # 1) 小波分解
        LH, HL, HH, LL = self.dwt(x)

        # 2) 高频子带软阈值（自适应按通道尺度化阈值）
        eps = 1e-6
        m_LH = LH.abs().mean(dim=(2, 3), keepdim=True) + eps
        m_HL = HL.abs().mean(dim=(2, 3), keepdim=True) + eps
        m_HH = HH.abs().mean(dim=(2, 3), keepdim=True) + eps

        t = torch.sigmoid(self.theta)  # (3,C,1,1), 映射到 0~1
        thr_LH = t[0].unsqueeze(0) * m_LH
        thr_HL = t[1].unsqueeze(0) * m_HL
        thr_HH = t[2].unsqueeze(0) * m_HH

        LH_hat = self.soft_threshold(LH, thr_LH)
        HL_hat = self.soft_threshold(HL, thr_HL)
        HH_hat = self.soft_threshold(HH, thr_HH)

        # 3) 方向性门控（通道级）：为 LH/HL/HH 引入 Sigmoid 门
        g = torch.sigmoid(self.dir_gate)  # (3,C,1,1)
        LH_hat = LH_hat * g[0].unsqueeze(0)   # 加强/抑制对“垂直边”更敏感的通道
        HL_hat = HL_hat * g[1].unsqueeze(0)   # 加强/抑制对“水平边”更敏感的通道
        HH_hat = HH_hat * g[2].unsqueeze(0)   # 加强/抑制对“对角/角点”更敏感的通道

        # 4) 跨子带注意力（逐像素地决定更信任哪个方向）
        # 将三个子带堆成 [B, C, 3, h, w]，对 dim=2 做 softmax，得到跨子带权重
        h = LH_hat.size(-2)
        w = LH_hat.size(-1)
        stack3 = torch.stack([LH_hat, HL_hat, HH_hat], dim=2)  # [B,C,3,h,w]
        # a: [B,C,3,h,w] -> softmax over band-dimension
        attn_band = F.softmax(stack3.abs().mean(dim=1, keepdim=True), dim=2)  # 用跨通道的能量引导（更稳定）
        # 也可以直接对 stack3 做一个 1x1x1 的线性映射后 softmax，这里用能量引导更轻量

        # 按权重加权求和得到融合高频 H_mix（仍为 [B,C,h,w]）
        H_mix = (stack3 * attn_band).sum(dim=2)  # [B,C,h,w]

        # 5) 可学习子带再分配：将 H_mix 映射回 LH2/HL2/HH2，保证可以做 IDWT
        # 对每个通道有3个权重，softmax 到 3 个子带
        w_redis = F.softmax(self.sub_redistribute, dim=1)  # [C,3]
        # reshape 为 [1,C,3,1,1] 便于广播
        w_redis = w_redis.view(1, C, 3, 1, 1)
        # 将 H_mix 拓展成3份，然后乘以通道的再分配系数
        H_mix_exp = H_mix.unsqueeze(2)  # [B,C,1,h,w]
        H_redist = H_mix_exp * w_redis  # [B,C,3,h,w]
        # 拆回三路
        LH2 = H_redist[:, :, 0]
        HL2 = H_redist[:, :, 1]
        HH2 = H_redist[:, :, 2]

        # 6) 逆小波重建，得到重建特征 X_re
        X_re = self.idwt(LH2, HL2, HH2, LL)  # [B,C,H',W'] 与输入 H/W 基本一致
        # 裁剪 X_re 以匹配原始输入 x 的尺寸
        if X_re.shape[-2:] != x.shape[-2:]:
            X_re = X_re[:, :, :x.shape[2], :x.shape[3]]

        # 7) 通道注意力：SE（绝对重要性） + Softmax（相对分配）
        # 7.1 Softmax 通道归一化（可选FC增强可分性）
        gap_vec = F.adaptive_avg_pool2d(X_re, 1).view(B, C)  # [B,C]
        if self.use_fc:
            gap_vec = self.fc(gap_vec)                       # [B,C]
        w_softmax = F.softmax(gap_vec, dim=1).view(B, C, 1, 1)  # [B,C,1,1]

        # 7.2 SE 通道权重（Sigmoid）
        w_se = self.se(X_re)  # [B,C,1,1]

        # 8) 残差融合：输入经 softmax 权重强调（更“分配式”），重建分支经 SE 强调（更“绝对式”）
        out = x * w_softmax + self.gamma * (X_re * w_se)
        return out

class BasicConv(nn.Module):

    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, bn=True, relu=True, **kwargs):
        super(BasicConv, self).__init__()

        self.relu = relu
        self.use_bn = bn
        if is_3d:
            if deconv:
                self.conv = nn.ConvTranspose3d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv3d(in_channels, out_channels, bias=False, **kwargs)
            self.bn = nn.BatchNorm3d(out_channels)
        else:
            if deconv:
                self.conv = nn.ConvTranspose2d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
            self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        if self.relu:
            x = nn.LeakyReLU()(x)#, inplace=True)
        return x
class SpatialAttentionWithFrequency(nn.Module):
    def __init__(self, in_channels):
        """
        使用频域处理增强空间注意力图
        :param in_channels: 输入的通道数
        """
        super(SpatialAttentionWithFrequency, self).__init__()

        # 空间注意力卷积层
        self.conv1 = nn.Conv2d(in_channels, 1, kernel_size=7, stride=1, padding=3)

        # Sigmoid激活生成空间注意力图
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        前向传播，生成通过频域处理增强的空间注意力图
        :param x: 输入特征图
        :return: 生成的空间注意力图
        """
        batch_size, channels, height, width = x.size()

        # 时域空间注意力图生成（通过卷积）
        spatial_attention = self.conv1(x)

        # 使用傅里叶变换提取频域信息
        x_freq = fft.fft2(x)  # 进行二维傅里叶变换
        x_freq = torch.abs(x_freq)  # 获取频域的幅度谱（幅度可以反映细节信息）

        # 将频域信息与时域注意力图相结合
        spatial_attention = spatial_attention + x_freq.mean(dim=1, keepdim=True)  # 平均频域信息，保持通道维度

        # 使用Sigmoid激活生成空间注意力图
        attention_map = self.sigmoid(spatial_attention)

        # 按照注意力图加权输入
        output = x * attention_map
        return output
class SpatialAttentionWithMLP(nn.Module):
    def __init__(self, in_channels):
        """
        增强版空间注意力模块，通过MLP进行非线性变换增强空间注意力图的表达能力
        :param in_channels: 输入的通道数
        """
        super(SpatialAttentionWithMLP, self).__init__()

        # 空间注意力卷积层
        self.conv1 = nn.Conv2d(in_channels, 1, kernel_size=7, stride=1, padding=3)

        # 多层感知机（MLP）
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 32 * 32, in_channels * 8),  # 扁平化后的输入尺寸
            nn.ReLU(),
            nn.Linear(in_channels * 8, 1)
        )

        # Sigmoid激活生成空间注意力图
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        前向传播，生成带有非线性变换的空间注意力图
        :param x: 输入特征图
        :return: 生成的空间注意力图
        """
        batch_size, channels, height, width = x.size()

        # 生成空间注意力图（使用卷积操作）
        spatial_attention = self.conv1(x)

        # 使用MLP进行非线性变换
        x_flat = x.view(batch_size, -1)  # 扁平化为(B, C*H*W)，确保大小匹配
        mlp_out = self.mlp(x_flat)  # 输出大小为 (B, 1)

        # 将 MLP 输出进行扩展，使其与空间大小对齐
        mlp_out = mlp_out.view(batch_size, 1, 1, 1)  # (B, 1, 1, 1)
        mlp_out = mlp_out.expand(-1, 1, height, width)  # 扩展为 (B, 1, H, W)

        # 将卷积和MLP的结果相加，进行融合
        spatial_attention = spatial_attention + mlp_out

        # 使用sigmoid激活生成注意力图
        attention_map = self.sigmoid(spatial_attention)

        # 按照注意力图加权输入
        output = x * attention_map
        return output
class SpatialAttentionWithFusion(nn.Module):
    """
    局部与全局特征融合空间注意力模块
    该模块结合了局部和全局信息，通过全局平均池化提取全局特征，
    并通过卷积提取局部特征，再将两者融合生成空间注意力图。
    """

    def __init__(self, input_channels, kernel_size=3):
        super(SpatialAttentionWithFusion, self).__init__()

        # 全局平均池化，用于捕获全局特征
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # 局部卷积，用于提取局部特征
        self.local_conv = nn.Conv2d(input_channels, input_channels, kernel_size=kernel_size, padding=kernel_size // 2)

        # 最终生成注意力图的卷积层
        self.attention_conv = nn.Conv2d(input_channels * 2, 1, kernel_size=1)

        # 使用Sigmoid激活函数进行归一化
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_tensor):
        """
        :param input_tensor: 输入的张量，形状为 (batch_size, channels, height, width)
        :return: 加权后的输出张量
        """
        # 全局特征
        global_features = self.global_avg_pool(input_tensor)  # 形状为 (batch_size, channels, 1, 1)

        # 局部特征
        local_features = self.local_conv(input_tensor)  # 形状为 (batch_size, channels, height, width)

        # 将全局特征广播到空间维度与输入张量相同
        global_features = global_features.expand(-1, -1, input_tensor.size(2),
                                                 input_tensor.size(3))  # (batch_size, channels, height, width)

        # 将全局与局部特征进行拼接
        fused_features = torch.cat([local_features, global_features],
                                   dim=1)  # 拼接后形状为 (batch_size, 2*channels, height, width)

        # 通过卷积层生成最终的空间注意力图
        attention_map = self.attention_conv(fused_features)  # 形状为 (batch_size, 1, height, width)
        attention_map = self.sigmoid(attention_map)  # 使用Sigmoid进行归一化

        # 输出加权后的输入张量
        output_tensor = input_tensor * attention_map  # 逐元素相乘

        return output_tensor
class SelfAttentionSpatialAttention(nn.Module):
    def __init__(self, in_channels):
        """
        自注意力机制空间注意力模块
        :param in_channels: 输入通道数
        """
        super(SelfAttentionSpatialAttention, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        前向传播
        :param x: 输入特征图
        :return: 自注意力加权后的输出特征图
        """
        batch_size, channels, height, width = x.size()

        # 生成 Query, Key, Value
        query = self.query_conv(x).view(batch_size, -1, height * width)  # (B, C/8, H*W)
        key = self.key_conv(x).view(batch_size, -1, height * width)  # (B, C/8, H*W)
        value = self.value_conv(x).view(batch_size, -1, height * width)  # (B, C, H*W)

        # 计算自注意力关系权重
        attention = torch.bmm(query.permute(0, 2, 1), key)  # (B, H*W, H*W)
        attention = self.softmax(attention)  # 对最后一个维度做归一化

        # 根据注意力权重加权 Value
        out = torch.bmm(value, attention.permute(0, 2, 1))  # (B, C, H*W)
        out = out.view(batch_size, channels, height, width)  # 恢复为特征图形状

        # 将注意力结果加到输入特征图上（残差连接）
        output = x + out
        return output

class MultiScaleConvSpatialAttention(nn.Module):
    def __init__(self, in_channels):
        """
        使用多尺度卷积生成空间注意力图
        :param in_channels: 输入的通道数
        """
        super(MultiScaleConvSpatialAttention, self).__init__()

        self.conv3x3 = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=False)
        self.conv5x5 = nn.Conv2d(in_channels, 1, kernel_size=5, padding=2, bias=False)
        self.conv7x7 = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        生成空间注意力图，并加权输入特征
        :param x: 输入特征图
        :return: 加权后的输出特征图
        """
        # 通过不同尺度的卷积生成不同的空间注意力图
        attention_map_3x3 = self.conv3x3(x)
        attention_map_5x5 = self.conv5x5(x)
        attention_map_7x7 = self.conv7x7(x)

        # 将所有注意力图进行融合
        attention_map = attention_map_3x3 + attention_map_5x5 + attention_map_7x7
        attention_map = self.sigmoid(attention_map)

        # 按照注意力图加权输入特征
        output = x * attention_map
        return output

class Conv2x(nn.Module):

    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, concat=True, keep_concat=True, bn=True, relu=True, keep_dispc=False):
        super(Conv2x, self).__init__()
        self.concat = concat
        self.is_3d = is_3d 
        if deconv and is_3d: 
            kernel = (4, 4, 4)
        elif deconv:
            kernel = 4
        else:
            kernel = 3

        if deconv and is_3d and keep_dispc:
            kernel = (1, 4, 4)
            stride = (1, 2, 2)
            padding = (0, 1, 1)
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=stride, padding=padding)
        else:
            self.conv1 = BasicConv(in_channels, out_channels, deconv, is_3d, bn=True, relu=True, kernel_size=kernel, stride=2, padding=1)

        if self.concat: 
            mul = 2 if keep_concat else 1
            self.conv2 = BasicConv(out_channels*2, out_channels*mul, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1)
        else:
            self.conv2 = BasicConv(out_channels, out_channels, False, is_3d, bn, relu, kernel_size=3, stride=1, padding=1)

    def forward(self, x, rem):
        x = self.conv1(x)
        if x.shape != rem.shape:
            x = F.interpolate(
                x,
                size=(rem.shape[-2], rem.shape[-1]),
                mode='nearest')
        if self.concat:
            x = torch.cat((x, rem), 1)
        else: 
            x = x + rem
        x = self.conv2(x)
        return x
class LayerNormSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        引入层归一化（Layer Normalization）的SE模块
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(LayerNormSEBlock, self).__init__()

        # LayerNorm用于标准化每个样本的所有特征
        self.layer_norm = nn.LayerNorm(in_channels)

        # SE模块的全连接层，用于学习通道的压缩比例
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)  # 降维
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)  # 恢复维度
        self.relu = nn.ReLU(inplace=True)  # ReLU 激活
        self.sigmoid = nn.Sigmoid()  # Sigmoid 激活生成注意力权重
        self.attn_map = None  # 初始化为 None，避免 AttributeError

    def forward(self, x):
        b, c, h, w = x.size()  # 获取输入的维度

        # 1. 应用层归一化
        # 先展平空间维度 [b, c, h * w]，然后在通道维度上进行归一化
        x = x.view(b, c, -1)  # 将空间维度展平
        x = x.permute(0, 2, 1)  # 调整维度以使得LayerNorm应用于通道维度
        x = self.layer_norm(x)  # 在通道维度上进行归一化
        x = x.permute(0, 2, 1)  # 恢复通道和空间维度的顺序
        x = x.view(b, c, h, w)  # 恢复原始的空间形状

        # 2. 通过全局池化得到每个通道的全局信息
        avg_pool = self.global_avg_pool(x)  # 对每个通道进行全局平均池化
        avg_pool = avg_pool.view(b, c)  # 展平以便输入到全连接层

        # 3. 计算通道的注意力权重
        y = self.fc1(avg_pool)  # 降维
        y = self.relu(y)
        y = self.fc2(y)  # 恢复维度
        y = self.sigmoid(y)  # 生成通道注意力权重
        
        # 4. 按通道加权输入特征
        # 将 y 显式返回，它是 [B, C] 的 Tensor
        attn_vec = y.detach()
        y_w = y.view(b, c, 1, 1)  # 将注意力权重调整为 [b, c, 1, 1] 的形状
        output = x * y_w  # 按通道加权输入特征
        # 强力调试打印
        # 即使没有 val_id 也可以通过其他方式限制打印频率
        if not hasattr(self, "_print_once"):
            print(f"\n[DEBUG SUBMODULE] LayerNormSEBlock.forward returning 2 items. Shapes: {output.shape}, {attn_vec.shape}")
            self._print_once = True
        return output, attn_vec
class AsymmetricConvSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        使用非对称卷积的SE模块。
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(AsymmetricConvSEBlock, self).__init__()

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.conv1_1x3 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv1_3x1 = nn.Conv2d(in_channels // reduction, in_channels // reduction, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()

        # 使用全局平均池化提取通道信息
        avg_pool = self.global_avg_pool(x)
        y = self.conv1_1x3(avg_pool)  # 1x3 非对称卷积
        y = self.conv1_3x1(y)  # 3x1 非对称卷积
        y = self.relu(y)
        y = self.conv2(y)  # 恢复通道维度
        y = self.sigmoid(y).view(b, c, 1, 1)  # 生成注意力权重

        # 按通道加权输入特征
        output = x * y
        return output
class MaxAttentionSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        改用最大值注意力的SE模块。
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(MaxAttentionSEBlock, self).__init__()

        self.global_max_pool = nn.AdaptiveMaxPool2d(1)  # 全局最大池化
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()

        # 使用全局最大池化提取通道信息
        max_pool = self.global_max_pool(x).view(b, c)
        y = self.fc1(max_pool)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y).view(b, c, 1, 1)  # 生成注意力权重

        # 按通道加权输入特征
        output = x * y
        return output
class ResidualAttentionBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        注意力残差机制模块，结合SE模块与残差连接。
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(ResidualAttentionBlock, self).__init__()

        # SE模块部分
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False)  # 降维
        self.relu = nn.ReLU(inplace=True)  # ReLU 激活
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)  # 恢复维度
        self.sigmoid = nn.Sigmoid()  # Sigmoid 激活生成权重

    def forward(self, x):
        # SE模块的注意力计算
        avg_pool = self.global_avg_pool(x)  # 全局平均池化
        y = self.conv1(avg_pool)  # 降维
        y = self.relu(y)
        y = self.conv2(y)  # 恢复维度
        y = self.sigmoid(y)  # 生成注意力权重

        # 注意力残差机制
        attention_output = x * y  # 按通道加权输入特征
        residual_output = x + attention_output  # 加入残差连接

        return residual_output  # 输出加了残差连接的注意力输出
class AttentionFusionSpatialAttention(nn.Module):
    def __init__(self, in_channels):
        """
        使用注意力融合机制生成空间注意力图
        :param in_channels: 输入的通道数
        """
        super(AttentionFusionSpatialAttention, self).__init__()

        # 全局池化，生成相同大小的池化图
        self.avg_pool = nn.AdaptiveAvgPool2d((10, 23))  # 输出大小设置为32x32，匹配输入特征图
        self.max_pool = nn.AdaptiveMaxPool2d((10, 23))  # 输出大小设置为32x32，匹配输入特征图
        self.l2_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)  # 用均值池化模拟L2池化

        self.conv = nn.Conv2d(in_channels * 3, 1, kernel_size=1, bias=False)  # 融合多个池化的输出

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        生成融合后的空间注意力图，并加权输入特征
        :param x: 输入特征图
        :return: 加权后的输出特征图
        """
        # 获取不同池化方式的输出，确保池化后的大小与输入特征图一致
        h, w = x.shape[-2], x.shape[-1]
        avg_pool = F.adaptive_avg_pool2d(x, (h, w))
        max_pool = F.adaptive_max_pool2d(x, (h, w))
        l2_pool = self.l2_pool(x)

        # 拼接多个池化输出，得到一个多维特征图
        fused_attention = torch.cat([avg_pool, max_pool, l2_pool], dim=1)

        # 通过卷积融合所有池化方式的特征
        attention_map = self.conv(fused_attention)
        attention_map = self.sigmoid(attention_map)

        # 按照注意力图加权输入特征
        output = x * attention_map
        return output
class SelfAttentionSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        融合自注意力机制的SE模块。
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(SelfAttentionSEBlock, self).__init__()

        # SE模块
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()

        # 自注意力机制
        self.query = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        b, c, h, w = x.size()

        # 1. 通道注意力机制
        avg_pool = self.global_avg_pool(x).view(b, c)  # 全局平均池化
        y = self.fc1(avg_pool)
        y = nn.ReLU()(y)
        y = self.fc2(y)
        y_channel = self.sigmoid(y).view(b, c, 1, 1)  # 通道权重

        # 2. 自注意力机制
        q = self.query(x).view(b, -1, h * w)  # [B, C//8, H*W]
        k = self.key(x).view(b, -1, h * w)  # [B, C//8, H*W]
        v = self.value(x).view(b, c, h * w)  # [B, C, H*W]

        attention = torch.bmm(q.permute(0, 2, 1), k)  # [B, H*W, H*W]
        attention = self.softmax(attention)  # 归一化
        attention = torch.bmm(v, attention.permute(0, 2, 1))  # [B, C, H*W]
        attention = attention.view(b, c, h, w)  # 恢复形状

        # 3. 融合通道和自注意力
        output = x * y_channel + attention  # 通道和自注意力加权融合
        return output
class MultiScaleSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        引入多尺度池化的SE模块
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        """
        super(MultiScaleSEBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)  # 全局最大池化
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False)  # 降维
        self.relu = nn.ReLU(inplace=True)  # ReLU 激活
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)  # 恢复维度
        self.sigmoid = nn.Sigmoid()  # Sigmoid 激活生成权重

    def forward(self, x):
        b, c, _, _ = x.size()  # 获取输入维度
        # 多尺度池化
        avg_pool = self.global_avg_pool(x)  # 全局平均池化
        max_pool = self.global_max_pool(x)  # 全局最大池化
        # 融合池化特征（加和方式）
        y = avg_pool + max_pool  # 将平均池化和最大池化结果相加(可以继续缝合门控，通道拼接)
        y = self.conv1(y)  # 降维
        y = self.relu(y)
        y = self.conv2(y)  # 恢复维度
        y = self.sigmoid(y)  # 生成注意力权重
        return x * y  # 加权输入特征
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        Squeeze-and-Excitation (SE) 模块
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例，用于降低通道维度
        """
        super(SEBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        # 使用卷积代替全连接层，调整通道数
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False)  # 降维
        self.relu = nn.ReLU(inplace=True)  # ReLU 激活函数
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)  # 恢复维度
        self.sigmoid = nn.Sigmoid()  # Sigmoid 激活函数，用于生成通道注意力权重

    def forward(self, x):
        b, c, _, _ = x.size()  # 获取输入张量的批量大小和通道数
        # Squeeze操作：通过全局平均池化提取全局信息
        y = self.global_avg_pool(x)  # 输出形状：[批量, 通道, 1, 1]
        # Excitation操作：通过两层卷积计算注意力权重
        y = self.conv1(y)  # 降维，形状变为 [批量, 通道 // reduction, 1, 1]
        y = self.relu(y)  # ReLU 激活
        y = self.conv2(y)  # 恢复维度，形状变为 [批量, 通道, 1, 1]
        y = self.sigmoid(y)  # 生成注意力权重
        # 将注意力权重应用到输入张量
        return x * y  # 按通道加权输入特征
# class LayerNormSEBlock(nn.Module):
#     def __init__(self, in_channels, reduction=16):
#         """
#         引入层归一化（Layer Normalization）的SE模块
#         :param in_channels: 输入的通道数
#         :param reduction: 压缩比例
#         """
#         super(LayerNormSEBlock, self).__init__()

#         # LayerNorm用于标准化每个样本的所有特征
#         self.layer_norm = nn.LayerNorm(in_channels)

#         # SE模块的全连接层，用于学习通道的压缩比例
#         self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
#         self.fc1 = nn.Linear(in_channels, in_channels // reduction)  # 降维
#         self.fc2 = nn.Linear(in_channels // reduction, in_channels)  # 恢复维度
#         self.relu = nn.ReLU(inplace=True)  # ReLU 激活
#         self.sigmoid = nn.Sigmoid()  # Sigmoid 激活生成注意力权重

#     def forward(self, x):
#         b, c, h, w = x.size()  # 获取输入的维度

#         # 1. 应用层归一化
#         # 先展平空间维度 [b, c, h * w]，然后在通道维度上进行归一化
#         x = x.view(b, c, -1)  # 将空间维度展平
#         x = x.permute(0, 2, 1)  # 调整维度以使得LayerNorm应用于通道维度
#         x = self.layer_norm(x)  # 在通道维度上进行归一化
#         x = x.permute(0, 2, 1)  # 恢复通道和空间维度的顺序
#         x = x.view(b, c, h, w)  # 恢复原始的空间形状

#         # 2. 通过全局池化得到每个通道的全局信息
#         avg_pool = self.global_avg_pool(x)  # 对每个通道进行全局平均池化
#         avg_pool = avg_pool.view(b, c)  # 展平以便输入到全连接层

#         # 3. 计算通道的注意力权重
#         y = self.fc1(avg_pool)  # 降维
#         y = self.relu(y)
#         y = self.fc2(y)  # 恢复维度
#         y = self.sigmoid(y)  # 生成通道注意力权重

#         # 4. 按通道加权输入特征
#         y = y.view(b, c, 1, 1)  # 将注意力权重调整为 [b, c, 1, 1] 的形状
#         output = x * y  # 按通道加权输入特征

#         return output
class BasicConv_IN(nn.Module):

    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, IN=True, relu=True, **kwargs):
        super(BasicConv_IN, self).__init__()

        self.relu = relu
        self.use_in = IN
        if is_3d:
            if deconv:
                self.conv = nn.ConvTranspose3d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv3d(in_channels, out_channels, bias=False, **kwargs)
            self.IN = nn.InstanceNorm3d(out_channels)
        else:
            if deconv:
                self.conv = nn.ConvTranspose2d(in_channels, out_channels, bias=False, **kwargs)
            else:
                self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
            self.IN = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        if self.use_in:
            x = self.IN(x)
        if self.relu:
            x = nn.LeakyReLU()(x)#, inplace=True)
        return x


class Conv2x_IN(nn.Module):

    def __init__(self, in_channels, out_channels, deconv=False, is_3d=False, concat=True, keep_concat=True, IN=True, relu=True, keep_dispc=False):
        super(Conv2x_IN, self).__init__()
        self.concat = concat
        self.is_3d = is_3d 
        if deconv and is_3d: 
            kernel = (4, 4, 4)
        elif deconv:
            kernel = 4
        else:
            kernel = 3

        if deconv and is_3d and keep_dispc:
            kernel = (1, 4, 4)
            stride = (1, 2, 2)
            padding = (0, 1, 1)
            self.conv1 = BasicConv_IN(in_channels, out_channels, deconv, is_3d, IN=True, relu=True, kernel_size=kernel, stride=stride, padding=padding)
        else:
            self.conv1 = BasicConv_IN(in_channels, out_channels, deconv, is_3d, IN=True, relu=True, kernel_size=kernel, stride=2, padding=1)

        if self.concat: 
            mul = 2 if keep_concat else 1
            self.conv2 = BasicConv_IN(out_channels*2, out_channels*mul, False, is_3d, IN, relu, kernel_size=3, stride=1, padding=1)
        else:
            self.conv2 = BasicConv_IN(out_channels, out_channels, False, is_3d, IN, relu, kernel_size=3, stride=1, padding=1)

    def forward(self, x, rem):
        x = self.conv1(x)
        if x.shape != rem.shape:
            x = F.interpolate(
                x,
                size=(rem.shape[-2], rem.shape[-1]),
                mode='nearest')
        if self.concat:
            x = torch.cat((x, rem), 1)
        else: 
            x = x + rem
        x = self.conv2(x)
        return x


def groupwise_correlation(fea1, fea2, num_groups):
    B, C, H, W = fea1.shape
    assert C % num_groups == 0
    channels_per_group = C // num_groups
    cost = (fea1 * fea2).view([B, num_groups, channels_per_group, H, W]).mean(dim=2)
    assert cost.shape == (B, num_groups, H, W)
    return cost

def build_gwc_volume(refimg_fea, targetimg_fea, maxdisp, num_groups):
    B, C, H, W = refimg_fea.shape
    volume = refimg_fea.new_zeros([B, num_groups, maxdisp, H, W])
    for i in range(maxdisp):
        if i > 0:
            volume[:, :, i, :, i:] = groupwise_correlation(refimg_fea[:, :, :, i:], targetimg_fea[:, :, :, :-i],
                                                           num_groups)
        else:
            volume[:, :, i, :, :] = groupwise_correlation(refimg_fea, targetimg_fea, num_groups)
    volume = volume.contiguous()
    return volume
        



def norm_correlation(fea1, fea2):
    cost = torch.mean(((fea1/(torch.norm(fea1, 2, 1, True)+1e-05)) * (fea2/(torch.norm(fea2, 2, 1, True)+1e-05))), dim=1, keepdim=True)
    return cost

def build_norm_correlation_volume(refimg_fea, targetimg_fea, maxdisp):
    B, C, H, W = refimg_fea.shape
    volume = refimg_fea.new_zeros([B, 1, maxdisp, H, W])
    for i in range(maxdisp):
        if i > 0:
            volume[:, :, i, :, i:] = norm_correlation(refimg_fea[:, :, :, i:], targetimg_fea[:, :, :, :-i])
        else:
            volume[:, :, i, :, :] = norm_correlation(refimg_fea, targetimg_fea)
    volume = volume.contiguous()
    return volume

def correlation(fea1, fea2):
    cost = torch.sum((fea1 * fea2), dim=1, keepdim=True)
    return cost

def build_correlation_volume(refimg_fea, targetimg_fea, maxdisp):
    B, C, H, W = refimg_fea.shape
    volume = refimg_fea.new_zeros([B, 1, maxdisp, H, W])
    for i in range(maxdisp):
        if i > 0:
            volume[:, :, i, :, i:] = correlation(refimg_fea[:, :, :, i:], targetimg_fea[:, :, :, :-i])
        else:
            volume[:, :, i, :, :] = correlation(refimg_fea, targetimg_fea)
    volume = volume.contiguous()
    return volume



def build_concat_volume(refimg_fea, targetimg_fea, maxdisp):
    B, C, H, W = refimg_fea.shape
    volume = refimg_fea.new_zeros([B, 2 * C, maxdisp, H, W])
    for i in range(maxdisp):
        if i > 0:
            volume[:, :C, i, :, :] = refimg_fea[:, :, :, :]
            volume[:, C:, i, :, i:] = targetimg_fea[:, :, :, :-i]
        else:
            volume[:, :C, i, :, :] = refimg_fea
            volume[:, C:, i, :, :] = targetimg_fea
    volume = volume.contiguous()
    return volume

def disparity_regression(x, maxdisp):
    assert len(x.shape) == 4
    disp_values = torch.arange(0, maxdisp, dtype=x.dtype, device=x.device)
    disp_values = disp_values.view(1, maxdisp, 1, 1)
    return torch.sum(x * disp_values, 1, keepdim=True)


class FeatureAtt(nn.Module):
    def __init__(self, cv_chan, feat_chan):
        super(FeatureAtt, self).__init__()

        self.feat_att = nn.Sequential(
            BasicConv(feat_chan, feat_chan//2, kernel_size=1, stride=1, padding=0),
            nn.Conv2d(feat_chan//2, cv_chan, 1))

    def forward(self, cv, feat):
        '''
        '''
        feat_att = self.feat_att(feat).unsqueeze(2)
        cv = torch.sigmoid(feat_att)*cv
        return cv

def context_upsample(disp_low, up_weights):
    ###
    # cv (b,1,h,w)
    # sp (b,9,4*h,4*w)
    ###
    b, c, h, w = disp_low.shape
        
    disp_unfold = F.unfold(disp_low.reshape(b,c,h,w),3,1,1).reshape(b,-1,h,w)
    disp_unfold = F.interpolate(disp_unfold,(h*4,w*4),mode='nearest').reshape(b,9,h*4,w*4)

    disp = (disp_unfold*up_weights).sum(1)
        
    return disp

class Propagation(nn.Module):
    def __init__(self):
        super(Propagation, self).__init__()
        self.replicationpad = nn.ReplicationPad2d(1)

    def forward(self, disparity_samples):

        one_hot_filter = torch.zeros(5, 1, 3, 3, device=disparity_samples.device).float()
        one_hot_filter[0, 0, 0, 0] = 1.0
        one_hot_filter[1, 0, 1, 1] = 1.0
        one_hot_filter[2, 0, 2, 2] = 1.0
        one_hot_filter[3, 0, 2, 0] = 1.0
        one_hot_filter[4, 0, 0, 2] = 1.0
        disparity_samples = self.replicationpad(disparity_samples)
        aggregated_disparity_samples = F.conv2d(disparity_samples,
                                                    one_hot_filter,padding=0)
                                                    
        return aggregated_disparity_samples
        

class Propagation_prob(nn.Module):
    def __init__(self):
        super(Propagation_prob, self).__init__()
        self.replicationpad = nn.ReplicationPad3d((1, 1, 1, 1, 0, 0))

    def forward(self, prob_volume):
        one_hot_filter = torch.zeros(5, 1, 1, 3, 3, device=prob_volume.device).float()
        one_hot_filter[0, 0, 0, 0, 0] = 1.0
        one_hot_filter[1, 0, 0, 1, 1] = 1.0
        one_hot_filter[2, 0, 0, 2, 2] = 1.0
        one_hot_filter[3, 0, 0, 2, 0] = 1.0
        one_hot_filter[4, 0, 0, 0, 2] = 1.0

        prob_volume = self.replicationpad(prob_volume)
        prob_volume_propa = F.conv3d(prob_volume, one_hot_filter,padding=0)


        return prob_volume_propa
# ====================================================================
# 下面是GSHalfConv及其依赖的模块
# ====================================================================

class HalfConv(nn.Module):
    def __init__(self, dim: int, n_div: int = 2, kernel_size: int = 3):
        super().__init__()
        assert n_div >= 2, "n_div 至少为 2 才有“半卷积”之意"
        self.dim_conv = dim // n_div
        self.dim_skip = dim - self.dim_conv
        padding = kernel_size // 2
        self.partial_conv = nn.Conv2d(self.dim_conv, self.dim_conv,
                                      kernel_size=kernel_size, stride=1,
                                      padding=padding, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x_conv, x_skip = torch.split(x, [self.dim_conv, self.dim_skip], dim=1)
        x_conv = self.partial_conv(x_conv)
        out = torch.cat((x_conv, x_skip), dim=1)
        return out

def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    b, c, h, w = x.shape
    if groups <= 1 or c % groups != 0:
        return x
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w)
    x = x.transpose(1, 2).contiguous()
    x = x.view(b, c, h, w)
    return x

class SEGate(nn.Module):
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        w = self.pool(x)
        w = self.fc1(w)
        w = self.act(w)
        w = self.fc2(w)
        w = self.gate(w)
        return x * w

class DWConvPW(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size,
                            stride=1, padding=padding, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.act(x)
        return x

class GSHalfConv(nn.Module):
    def __init__(self, dim: int, groups: int = 3,
                 n_div: int = 2, se_reduction: int = 4,
                 shuffle_groups: int = 3, dw_kernel: int = 3):
        super().__init__()
        assert groups >= 1, "groups 至少为 1"
        base = dim // groups
        remainder = dim - base * (groups - 1)
        self.group_dims = [base] * (groups - 1) + [remainder]
        
        self.group_blocks = nn.ModuleList([
            HalfConv(d, n_div=n_div, kernel_size=3) for d in self.group_dims
        ])
        
        self.groups = groups
        self.shuffle_groups = shuffle_groups if (dim % shuffle_groups == 0) else 1
        self.mix = DWConvPW(dim, kernel_size=dw_kernel)
        self.se = SEGate(dim, reduction=se_reduction)
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        xs = torch.split(x, self.group_dims, dim=1)
        
        outs = []
        for t, blk in zip(xs, self.group_blocks):
            outs.append(blk(t))
        
        out = torch.cat(outs, dim=1)
        out = channel_shuffle(out, self.shuffle_groups)
        out = self.mix(out)
        out = self.se(out)
        out = self.norm(out)
        out = identity + self.res_scale * out
        return out

# ====================================================================
# 下面是 GroupKANTransform 及其依赖的模块
# ====================================================================

class KANLinear(nn.Module):

    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        # 这里简单用 Linear 代替，保证代码可跑
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)

# =========================
# 工具函数
# =========================

def trunc_normal_(tensor, mean=0., std=1.):
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)
    return tensor

# =========================
# 组内通道 KAN 映射（论文 GKT 中的组内 Φ(g)）
# 输入/输出：[B, N, C]
# =========================

class GroupKANChannelBlock(nn.Module):

    def __init__(self, in_channels, group=16, grid_size=5, spline_order=3):
        super(GroupKANChannelBlock, self).__init__()
        assert in_channels % group == 0, "in_channels must be divisible by group"
        self.in_channels = in_channels
        self.group = group
        self.ch_per_group = in_channels // group

        self.group_kan = nn.ModuleList([
            KANLinear(self.ch_per_group, self.ch_per_group,
                      grid_size=grid_size, spline_order=spline_order)
            for _ in range(group)
        ])

    def forward(self, x):
        # x: [B, N, C]
        B, N, C = x.shape
        group_outputs = []
        for g in range(self.group):
            ch_start = g * self.ch_per_group
            ch_end = (g + 1) * self.ch_per_group
            x_g = x[:, :, ch_start:ch_end]          # [B, N, ch_per_group]
            x_g = x_g.reshape(B * N, self.ch_per_group)
            kan_out = self.group_kan[g](x_g)        # [B*N, ch_per_group]
            kan_out = kan_out.view(B, N, self.ch_per_group)
            group_outputs.append(kan_out)
        x_out = torch.cat(group_outputs, dim=2)      # [B, N, C]
        return x_out

# =========================
# PW+DW 卷积：负责跨组和空间交互
# 输入/输出：[B, N, C]
# =========================

class PWDWConv(nn.Module):
    def __init__(self, dim=768, expansion=1):
        super(PWDWConv, self).__init__()
        hidden_dim = dim * expansion

        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)

        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1,
                                bias=True, groups=hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x, H, W):
        # x: [B, N, C] 其中 N = H * W
        B, N, C = x.shape
        assert N == H * W, "N must be equal to H*W for reshape"

        x = x.transpose(1, 2).view(B, C, H, W)   # [B, C, H, W]

        x = self.pwconv1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.dwconv(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = x.flatten(2).transpose(1, 2)         # [B, N, C]
        return x

# =========================
# 纯 GKT 模块（无 GKA）
# - 输入：x [B, N, C]，外加 H, W（N = H*W）
# - 输出：same shape [B, N, C]
# - 结构：多层（GroupKANChannelBlock + PWDWConv）残差堆叠
# =========================

class GroupKANTransform(nn.Module):
    def __init__(self,
                 dim,
                 num_gkt_layers=3,
                 group_kan_num=16,
                 drop=0.0):
        super().__init__()
        assert dim % group_kan_num == 0, "dim must be divisible by group_kan_num"
        self.dim = dim
        self.group_kan_num = group_kan_num

        self.drop = nn.Dropout(drop)

        # 多层 GKT：组内通道 KAN + PWDWConv
        self.gkt_fc = nn.ModuleList([
            GroupKANChannelBlock(dim, group=self.group_kan_num)
            for _ in range(num_gkt_layers)
        ])
        self.gkt_conv = nn.ModuleList([
            PWDWConv(dim) for _ in range(num_gkt_layers)
        ])
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                fan_out //= m.groups
                m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x, H, W):
        """
        x: [B, N, C],  N = H * W
        return: [B, N, C]
        """
        # 多层 GKT：组内 KAN + PW/DW conv（带残差）
        for fc, conv in zip(self.gkt_fc, self.gkt_conv):
            residual = x
            x = fc(x)                # GroupKANChannelBlock, [B, N, C]
            x = conv(x, H, W)        # PWDWConv, [B, N, C]
            x = residual + self.drop(x)
        return x


# ============================================================
# ⭐ 魔改创新模块：MS-GKT
# Multi-Scale Grouped Kolmogorov Transform Block
# 多尺度分组 KAN 变换块
#
# 设计思路：
#   1）保持原始 GKT 路径（GroupKANTransform），负责“功能性通道非线性 + 空间建模”
#   2）新增本地卷积分支：在原分辨率上用轻量卷积捕获局部纹理与边缘细节
#   3）引入通道注意力门控：根据全局语义自适应调节两条分支的贡献
#   4）整体残差形式输出：输出 = 输入 + gate_kan * F_kan + gate_loc * F_local
#   5）输入/输出尺寸不变：[B, C, H, W] -> [B, C, H, W]
# ============================================================

class MultiScaleGroupKANTransformCV(nn.Module):
    """
    MS-GKT：Multi-Scale Grouped Kolmogorov Transform Block
    多尺度分组 KAN 变换块
    适用场景：
        - 可作为 U-Net / FPN / SegFormer / ConvNeXt / Mamba 等骨干中的
          “功能性替换块”或“增强块”，直接插在 BCHW 流程中使用。
    """
    def __init__(self,
                 dim,
                 num_gkt_layers=3,
                 group_kan_num=16,
                 drop=0.0,
                 local_expansion=1):
        super().__init__()
        self.dim = dim

        # ① 原始 GKT 路径（token 形式的 GroupKANTransform）
        self.kan_core = GroupKANTransform(
            dim=dim,
            num_gkt_layers=num_gkt_layers,
            group_kan_num=group_kan_num,
            drop=drop
        )

        # ② 本地卷积分支（完全在 BCHW 空间域操作）
        #    使用深度可分卷积捕获局部结构 + 1x1 卷积做通道重映射
        hidden_dim = dim * local_expansion
        self.local_conv = nn.Sequential(
            # 深度卷积：只在空间上卷积，每个通道独立
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            # 1x1 卷积：混合通道信息
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # 映射回原始通道数
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        # ③ 通道注意力门控：自适应融合 GKT 路径与本地卷积分支
        #    输入：全局池化后的通道描述向量 [B, C]
        #    输出：两个通道门控向量 [B, 2*C]，分别对应 GKT 分支和本地分支
        reduction = max(1, dim // 4)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, reduction),
            nn.ReLU(inplace=True),
            nn.Linear(reduction, dim * 2)  # 2*C，前 C 维给 GKT 分支，后 C 维给 local 分支
        )
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        # 初始化所有子模块参数
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                fan_out //= m.groups
                m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        """
        x: [B, C, H, W]
        return: [B, C, H, W]
        """
        B, C, H, W = x.shape
        assert C == self.dim, "输入通道数必须与 dim 一致"

        # ---------- 分支一：GKT（KAN + 卷积）路径 ----------
        # BCHW -> BNC（token 形式）
        x_tok = x.flatten(2).transpose(1, 2)        # [B, N, C], N=H*W
        kan_tok = self.kan_core(x_tok, H, W)        # [B, N, C]
        # BNC -> BCHW
        kan_feat = kan_tok.transpose(1, 2).view(B, C, H, W)  # [B, C, H, W]

        # ---------- 分支二：本地卷积分支 ----------
        local_feat = self.local_conv(x)             # [B, C, H, W]

        # ---------- 通道注意力门控 ----------
        # 使用输入 x 做全局平均池化，得到图像级通道描述
        # pool: [B, C, 1, 1] -> [B, C]
        pool = F.adaptive_avg_pool2d(x, output_size=1).view(B, C)
        # MLP 生成两个分支的通道权重 [B, 2*C]
        gates = self.channel_mlp(pool)              # [B, 2*C]
        gates = self.sigmoid(gates)                 # 归一化到 [0,1]
        # 拆分为 GKT 分支门控和 local 分支门控：[B, C] + [B, C]
        gate_kan, gate_local = gates.chunk(2, dim=1)
        gate_kan = gate_kan.view(B, C, 1, 1)
        gate_local = gate_local.view(B, C, 1, 1)

        # ---------- 分支融合 + 残差输出 ----------
        # 输出 = 原始输入 + gated_GKT + gated_local
        out = x + gate_kan * kan_feat + gate_local * local_feat
        return out
class Converse2D(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, scale=1, padding=2, padding_mode='circular', eps=1e-5):                                                                                                                                                                     # 微信公众号:CV缝合救星
        super(Converse2D, self).__init__()
        """
        Converse2D Operator for Image Restoration Tasks.
        Args:
            x (Tensor): Input tensor of shape (N, in_channels, H, W), where
                        N is the batch size, H and W are spatial dimensions.
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the operation.
            kernel_size (int): Size of the kernel.
            scale (int): Upsampling factor. For example, `scale=2` doubles the resolution.
            padding (int): Padding size. Recommended value is `kernel_size - 1`.
            padding_mode (str, optional): Padding method. One of {'reflect', 'replicate', 'circular', 'constant'}.
                                        Default is `circular`.
            eps (float, optional): Small value added to denominators for numerical stability.
                                Default is a small value like 1e-5.
        Returns:
            Tensor: Output tensor of shape (N, out_channels, H * scale, W * scale), where spatial dimensions
                    are upsampled by the given scale factor.
        """
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size =  kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps
        # ensure depthwise
        assert self.out_channels == self.in_channels
        self.weight = nn.Parameter(torch.randn(1, self.in_channels, self.kernel_size, self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(1, self.in_channels, 1, 1))
        self.weight.data = nn.functional.softmax(self.weight.data.view(1,self.in_channels,-1), dim=-1).view(1, self.in_channels, self.kernel_size, self.kernel_size)                                                                                                                                                                     # 微信公众号:CV缝合救星
        
    def forward(self, x):
        # Save original dtype
        original_dtype = x.dtype
        x = x.to(torch.float32)
        weight = self.weight.to(torch.float32)

        if self.padding > 0:
            x = nn.functional.pad(x, pad=[self.padding, self.padding, self.padding, self.padding], mode=self.padding_mode, value=0)                                                                                                                                                                     # 微信公众号:CV缝合救星
        self.biaseps = torch.sigmoid(self.bias-9.0) + self.eps
        _, _, h, w = x.shape
        STy = self.upsample(x, scale=self.scale)
        if self.scale != 1:
            x = nn.functional.interpolate(x, scale_factor=self.scale, mode='nearest')                                                                                                                                                                     # 微信公众号:CV缝合救星
            # x = nn.functional.interpolate(x, scale_factor=self.scale, mode='bilinear',align_corners=False)
        # x = torch.zeros_like(x)
        FB = self.p2o(weight, (h*self.scale, w*self.scale))
        FBC = torch.conj(FB)
        F2B = torch.pow(torch.abs(FB), 2)
        FBFy = FBC*torch.fft.fftn(STy, dim=(-2, -1))
        
        FR = FBFy + torch.fft.fftn(self.biaseps*x, dim=(-2,-1))
        x1 = FB.mul(FR)
        FBR = torch.mean(self.splits(x1, self.scale), dim=-1, keepdim=False)                                                                                                                                                                     # 微信公众号:CV缝合救星
        invW = torch.mean(self.splits(F2B, self.scale), dim=-1, keepdim=False)                                                                                                                                                                     # 微信公众号:CV缝合救星
        invWBR = FBR.div(invW + self.biaseps)
        FCBinvWBR = FBC*invWBR.repeat(1, 1, self.scale, self.scale)
        FX = (FR-FCBinvWBR)/self.biaseps
        out = torch.real(torch.fft.ifftn(FX, dim=(-2, -1)))
        if self.padding > 0:
            out = out[..., self.padding*self.scale:-self.padding*self.scale, self.padding*self.scale:-self.padding*self.scale]                                                                                                                                                                     # 微信公众号:CV缝合救星
        return out.to(original_dtype)

    def splits(self, a, scale):
        '''
        Split tensor `a` into `scale x scale` distinct blocks.                                                                                                                                                                     # 微信公众号:CV缝合救星
        Args:
            a: Tensor of shape (..., W, H)
            scale: Split factor
        Returns:
            b: Tensor of shape (..., W/scale, H/scale, scale^2)                                                                                                                                                                     # 微信公众号:CV缝合救星
        '''
        *leading_dims, W, H = a.size()
        W_s, H_s = W // scale, H // scale
        # Reshape to separate the scale factors
        b = a.view(*leading_dims, scale, W_s, scale, H_s)
        # Generate the permutation order
        permute_order = list(range(len(leading_dims))) + [len(leading_dims) + 1, len(leading_dims) + 3, len(leading_dims), len(leading_dims) + 2]                                                                                                                                                                     # 微信公众号:CV缝合救星
        b = b.permute(*permute_order).contiguous()
        # Combine the scale dimensions
        b = b.view(*leading_dims, W_s, H_s, scale * scale)
        return b

    def p2o(self, psf, shape):
        '''
        Convert point-spread function to optical transfer function.
        otf = p2o(psf) computes the Fast Fourier Transform (FFT) of the
        point-spread function (PSF) array and creates the optical transfer
        function (OTF) array that is not influenced by the PSF off-centering.
        Args:
            psf: NxCxhxw
            shape: [H, W]
        Returns:
            otf: NxCxHxWx2
        '''
        otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
        otf[...,:psf.shape[-2],:psf.shape[-1]].copy_(psf)
        otf = torch.roll(otf, (-int(psf.shape[-2]/2), -int(psf.shape[-1]/2)), dims=(-2, -1))                                                                                                                                                                     # 微信公众号:CV缝合救星
        otf = torch.fft.fftn(otf, dim=(-2,-1))
        return otf

    def upsample(self, x, scale=3):
        '''s-fold upsampler
        Upsampling the spatial size by filling the new entries with zeros                                                                                                                                                                     # 微信公众号:CV缝合救星
        x: tensor image, NxCxWxH
        '''
        st = 0
        z = torch.zeros((x.shape[0], x.shape[1], x.shape[2]*scale, x.shape[3]*scale)).type_as(x)                                                                                                                                                                     # 微信公众号:CV缝合救星
        z[..., st::scale, st::scale].copy_(x)
        return z

    def upsample(self, x, scale=3):
        '''s-fold upsampler
        Upsampling the spatial size by filling the new entries with zeros                                                                                                                                                                     # 微信公众号:CV缝合救星
        x: tensor image, NxCxWxH
        '''
        st = 0
        z = torch.zeros((x.shape[0], x.shape[1], x.shape[2]*scale, x.shape[3]*scale)).type_as(x)                                                                                                                                                                     # 微信公众号:CV缝合救星
        z[..., st::scale, st::scale].copy_(x)
        return z
