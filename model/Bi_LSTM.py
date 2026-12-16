import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpatialFeatureExtractor(nn.Module):
    """空间特征提取器"""

    def __init__(self, input_channels, hidden_dim):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8))  # 压缩空间维度到固定尺寸
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            features: (B, hidden_dim * 8 * 8)
        """
        features = self.conv_layers(x)  # (B, hidden_dim, 8, 8)
        return features.view(features.size(0), -1)  # 展平为 (B, hidden_dim * 64)


class TemporalAttention(nn.Module):
    """时间注意力机制 - 针对LSTM输出优化"""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, lstm_outputs):
        """
        Args:
            lstm_outputs: (B, T, hidden_dim)
        Returns:
            attended: (B, hidden_dim)
        """
        B, T, hidden_dim = lstm_outputs.shape

        # 计算注意力
        Q = self.q_proj(lstm_outputs).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(lstm_outputs).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(lstm_outputs).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attended = torch.matmul(attn_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(B, T, hidden_dim)
        attended = self.out_proj(attended)

        # 全局平均池化得到最终表示
        return attended.mean(dim=1)  # (B, hidden_dim)


class SpatialFeatureReconstructor(nn.Module):
    """空间特征重构器"""

    def __init__(self, feature_dim, output_channels, target_height, target_width):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width
        self.hidden_channels = 64

        # 线性投影层
        self.linear_proj = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, self.hidden_channels * 8 * 8),
            nn.ReLU()
        )

        # 空间重构卷积层
        self.conv_layers = nn.Sequential(
            nn.ConvTranspose2d(self.hidden_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, output_channels, kernel_size=3, padding=1)
        )

        # 上采样到目标尺寸
        self.upsample = nn.Upsample(size=(target_height, target_width), mode='bilinear', align_corners=False)

    def forward(self, x):
        """
        Args:
            x: (B, feature_dim)
        Returns:
            reconstructed: (B, output_channels, target_height, target_width)
        """
        # 线性投影并重塑
        x = self.linear_proj(x)  # (B, hidden_channels * 64)
        x = x.view(x.size(0), self.hidden_channels, 8, 8)  # (B, hidden_channels, 8, 8)

        # 卷积重构
        x = self.conv_layers(x)  # (B, output_channels, 8, 8)

        # 上采样到目标尺寸
        x = self.upsample(x)  # (B, output_channels, target_height, target_width)

        return x


class PhysicsInformedOutput(nn.Module):
    """物理信息约束的输出层"""

    def __init__(self, in_channels, out_channels, rad_indices=None):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.rad_indices = rad_indices if rad_indices is not None else []

    def forward(self, x):
        x = self.conv(x)

        # 确保辐射通道非负
        if self.rad_indices:
            for idx in self.rad_indices:
                x[:, idx:idx + 1] = F.relu(x[:, idx:idx + 1])

        return x


class BiLSTMWeatherModel(nn.Module):
    """
    双向LSTM气象预测模型
    模仿SA-ConvLSTM的架构和接口设计
    """

    def __init__(self, input_channels=8, hidden_dim=128, output_channels=4,
                 seq_len=6, rad_indices=[2, 3], num_layers=2, num_heads=8,
                 dropout=0.2, height=25, width=29):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rad_indices = rad_indices
        self.height = height
        self.width = width

        # 空间特征提取器
        self.spatial_extractor = SpatialFeatureExtractor(input_channels, 64)

        # 计算空间特征维度
        self.spatial_feature_dim = 64 * 8 * 8  # 64 * 64 = 4096

        # 双向LSTM层
        self.bilstm = nn.LSTM(
            input_size=self.spatial_feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,  # 双向
            dropout=dropout if num_layers > 1 else 0
        )

        # 时间注意力机制
        self.temporal_attention = TemporalAttention(hidden_dim * 2, num_heads, dropout)  # *2因为双向

        # 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 因为是双向LSTM
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 空间特征重构器
        self.spatial_reconstructor = SpatialFeatureReconstructor(
            feature_dim=512,
            output_channels=64,
            target_height=height,
            target_width=width
        )

        # 物理约束输出层
        self.output_layer = PhysicsInformedOutput(64, output_channels, rad_indices)

    def forward(self, x):
        """
        Args:
            x: 输入张量，形状为 [B, input_channels, T, H, W]
        Returns:
            output: 预测结果，形状为 [B, output_channels, H, W]
        """
        B, C_total, T, H, W = x.size()
        x = x.permute(0, 2, 1, 3, 4)  # [B, T, input_channels, H, W]

        # 提取每个时间步的空间特征
        spatial_features = []
        for t in range(T):
            xt = x[:, t]  # [B, input_channels, H, W]
            spatial_feat = self.spatial_extractor(xt)  # [B, spatial_feature_dim]
            spatial_features.append(spatial_feat)

        # 堆叠为时间序列 [B, T, spatial_feature_dim]
        sequence_features = torch.stack(spatial_features, dim=1)

        # 双向LSTM处理时间序列
        lstm_outputs, _ = self.bilstm(sequence_features)  # [B, T, hidden_dim * 2]

        # 应用时间注意力机制
        attended_features = self.temporal_attention(lstm_outputs)  # [B, hidden_dim * 2]

        # 特征融合
        fused_features = self.feature_fusion(attended_features)  # [B, 512]

        # 空间特征重构
        reconstructed = self.spatial_reconstructor(fused_features)  # [B, 64, H, W]

        # 物理约束输出
        output = self.output_layer(reconstructed)  # [B, output_channels, H, W]

        return output
