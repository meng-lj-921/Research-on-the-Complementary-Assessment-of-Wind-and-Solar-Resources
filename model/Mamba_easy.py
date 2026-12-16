# =========================================================
#  Ultra‑Fast‑Mamba Weather Model (修正版)
#  解决 permute() 后 view() 引发的非连续张量 RuntimeError
# =========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightningMambaBlock(nn.Module):
    """Mamba Block"""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        # 线性变换 – 两路特征
        self.linear1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.linear2 = nn.Linear(d_model, d_model, bias=False)
        # 可学习时间权重
        self.temporal_weight = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, x):  # x: [B, L, D]
        x1, x2 = self.linear1(x).chunk(2, dim=-1)
        weighted = x1 * torch.sigmoid(self.temporal_weight)
        gated = weighted * torch.sigmoid(x2)
        return self.linear2(gated)


class UltraFastMambaWeatherModel(nn.Module):
    """ Mamba 天气预测 – 修复 view() 非连续问题"""

    def __init__(
        self,
        input_channels=8,
        output_channels=4,
        seq_len=6,
        rad_indices=[2, 3],
        d_model=128,
        n_layers=4,
        dropout=0.1,
        height=25,
        width=29,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.seq_len = seq_len
        self.d_model = d_model
        self.height = height
        self.width = width
        self.rad_indices = rad_indices
        self.n_layers = n_layers

        # 1️⃣ 空间编码 – 大幅降采样
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(input_channels, d_model // 2, 5, stride=2, padding=2),  # 25×29 → 13×15
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 7)),  # → 6×7
            nn.Conv2d(d_model // 2, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 2️⃣ Lightning‑Mamba 堆叠
        self.mamba_layers = nn.ModuleList([
            LightningMambaBlock(d_model) for _ in range(n_layers)
        ])

        # 3️⃣ 时间聚合 (1×1 Conv)
        self.time_conv = nn.Conv1d(seq_len, 1, 1)

        # 4️⃣ 线性解码
        self.decoder = nn.Linear(d_model, output_channels)

        self.dropout = nn.Dropout(dropout)

    # -----------------------------------------------------
    #  forward
    # -----------------------------------------------------
    def forward(self, x):  # x: [B, C, T, H, W]
        B, C, T, H, W = x.size()

        # 一次性处理所有时间步
        x_flat = x.reshape(B * T, C, H, W)  # 连续, reshape OK
        spatial_feat = self.spatial_encoder(x_flat)  # [B*T, D, 6, 7]

        # 重排 → [B, H_s*W_s, T, D]
        _, D, Hs, Ws = spatial_feat.shape
        spatial_feat = spatial_feat.reshape(B, T, D, Hs * Ws).permute(0, 3, 1, 2)
        B, HW, T, D = spatial_feat.shape

        # ⚠️ 关键修复①: 使用 reshape 代替 view
        mamba_input = spatial_feat.reshape(B * HW, T, D)

        # Lightning‑Mamba 堆叠
        x_out = mamba_input
        for layer in self.mamba_layers:
            x_out = layer(x_out) + x_out  # Residual
            x_out = self.dropout(x_out)

        # 时间聚合
        # ⚠️ 关键修复②: permute 后 contiguous() + reshape
        x_out = x_out.permute(0, 2, 1).contiguous()  # [B*HW, D, T]
        x_out = self.time_conv(x_out.reshape(B * HW * D, T, 1)).squeeze(-1)

        # ⚠️ 关键修复③: reshape 回 [B, HW, D]
        x_out = x_out.reshape(B, HW, D)

        # 解码
        output = self.decoder(x_out)  # [B, HW, 4]
        output = output.reshape(B, Hs, Ws, self.output_channels).permute(0, 3, 1, 2)  # [B, 4, 6, 7]

        # 上采样回原分辨率
        output = F.interpolate(output, size=(H, W), mode="bilinear", align_corners=False)
        return output

    # -----------------------------------------------------
    #  Info helper
    # -----------------------------------------------------
    def get_model_info(self):
        params = sum(p.numel() for p in self.parameters())
        return {
            "model_name": "Ultra‑Fast‑Mamba‑Weather (patched)",
            "total_parameters": params,
            "trainable_parameters": params,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "sequence_length": self.seq_len,
            "spatial_size": f"{self.height}x{self.width}",
            "architecture": "Lightning Spatial Encoder → Lightning Mamba ×{} → Fast Decoder".format(self.n_layers),
        }
