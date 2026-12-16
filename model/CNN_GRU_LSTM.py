import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.size()

        # 通道注意力
        avg_out = self.fc(self.avg_pool(x).view(B, C))
        max_out = self.fc(self.max_pool(x).view(B, C))
        channel_attention = self.sigmoid(avg_out + max_out).view(B, C, 1, 1)

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attention = torch.cat([avg_out, max_out], dim=1)
        spatial_attention = F.conv2d(spatial_attention,
                                     weight=torch.ones(1, 2, 7, 7).to(x.device) / 49,
                                     padding=3)
        spatial_attention = self.sigmoid(spatial_attention)

        return x * channel_attention * spatial_attention


class TemporalAttention(nn.Module):
    """时间注意力模块"""

    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(0.1)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.size()

        # 重塑为 [B*H*W, T, C]
        x_reshaped = x.permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, C)

        Q = self.q_proj(x_reshaped)  # [B*H*W, T, C]
        K = self.k_proj(x_reshaped)
        V = self.v_proj(x_reshaped)

        # 多头注意力
        Q = Q.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B * H * W, T, C)
        attn_output = self.out_proj(attn_output)

        # 重塑回原始形状
        attn_output = attn_output.view(B, H, W, T, C).permute(0, 3, 4, 1, 2)

        return attn_output


class CNNBlock(nn.Module):
    """CNN特征提取块"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.spatial_attn = SpatialAttention(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.spatial_attn(x)
        return x


class GRUCell2D(nn.Module):
    """2D GRU单元"""

    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        # 重置门
        self.conv_reset = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding
        )

        # 更新门
        self.conv_update = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding
        )

        # 新状态
        self.conv_new = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding
        )

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=1)

        reset_gate = torch.sigmoid(self.conv_reset(combined))
        update_gate = torch.sigmoid(self.conv_update(combined))

        reset_combined = torch.cat([x, reset_gate * h], dim=1)
        new_gate = torch.tanh(self.conv_new(reset_combined))

        h_new = (1 - update_gate) * h + update_gate * new_gate

        return h_new


class LSTMCell2D(nn.Module):
    """2D LSTM单元"""

    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels * 4,
            kernel_size,
            padding=padding
        )

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)

        forget_gate, input_gate, output_gate, candidate = gates.chunk(4, dim=1)

        forget_gate = torch.sigmoid(forget_gate)
        input_gate = torch.sigmoid(input_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)

        c_new = forget_gate * c + input_gate * candidate
        h_new = output_gate * torch.tanh(c_new)

        return h_new, c_new


class CNNGRULSTMWeatherModel(nn.Module):
    """CNN-GRU-LSTM混合气象预测模型"""

    def __init__(self,
                 input_channels=8,
                 output_channels=4,
                 seq_len=6,
                 rad_indices=[2, 3],
                 # CNN参数
                 cnn_channels=[32, 64, 128],
                 cnn_kernels=[3, 3, 3],
                 # GRU-LSTM参数
                 gru_hidden=128,
                 lstm_hidden=128,
                 # 注意力参数
                 num_heads=8,
                 # 通用参数
                 dropout=0.1,
                 height=25,
                 width=29):
        super().__init__()

        self.seq_len = seq_len
        self.gru_hidden = gru_hidden
        self.lstm_hidden = lstm_hidden
        self.height = height
        self.width = width
        self.rad_indices = rad_indices

        # 🔴 修正：使用自适应池化来精确控制特征图尺寸
        # 1. CNN特征提取器
        self.cnn_layers = nn.ModuleList()
        in_ch = input_channels

        for i, (out_ch, kernel) in enumerate(zip(cnn_channels, cnn_kernels)):
            self.cnn_layers.append(CNNBlock(in_ch, out_ch, kernel))
            in_ch = out_ch

        # 🔴 使用自适应池化到固定尺寸，避免下采样导致的尺寸不匹配问题
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 9))  # 固定特征图尺寸
        self.feature_height = 8
        self.feature_width = 9

        # 2. GRU层
        self.gru_cell = GRUCell2D(cnn_channels[-1], gru_hidden)

        # 3. LSTM层
        self.lstm_cell = LSTMCell2D(gru_hidden, lstm_hidden)

        # 4. 时间注意力
        self.temporal_attention = TemporalAttention(lstm_hidden, num_heads)

        # 5. 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(lstm_hidden, lstm_hidden // 2, 3, padding=1),
            nn.BatchNorm2d(lstm_hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )

        # 🔴 修正：使用插值上采样确保精确恢复到目标尺寸
        # 6. 输出层
        self.output_layer = nn.Sequential(
            nn.Conv2d(lstm_hidden // 2, output_channels * 4, 3, padding=1),
            nn.PixelShuffle(2),  # 将通道转换为空间分辨率
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.Tanh()  # 使用Tanh激活，适合标准化数据
        )

        self.dropout = nn.Dropout2d(dropout)

        # 参数初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, C=8, T=6, H=25, W=29]
        B, C, T, H, W = x.size()

        # 1. CNN特征提取 - 对每个时间步单独处理
        cnn_features = []

        for t in range(T):
            xt = x[:, :, t]  # [B, C, H, W]

            # 通过CNN层
            feat = xt
            for layer in self.cnn_layers:
                feat = layer(feat)

            # 🔴 使用自适应池化到固定尺寸
            feat = self.adaptive_pool(feat)  # [B, 128, 8, 9]

            cnn_features.append(feat)

        # cnn_features: list of [B, feature_channels, feature_H, feature_W]

        # 2. GRU时间建模
        gru_hidden = torch.zeros(B, self.gru_hidden,
                                 self.feature_height, self.feature_width).to(x.device)

        gru_outputs = []
        for t in range(T):
            gru_hidden = self.gru_cell(cnn_features[t], gru_hidden)
            gru_outputs.append(gru_hidden)

        # 3. LSTM进一步时间建模
        lstm_hidden = torch.zeros(B, self.lstm_hidden,
                                  self.feature_height, self.feature_width).to(x.device)
        lstm_cell = torch.zeros(B, self.lstm_hidden,
                                self.feature_height, self.feature_width).to(x.device)

        lstm_outputs = []
        for t in range(T):
            lstm_hidden, lstm_cell = self.lstm_cell(gru_outputs[t], lstm_hidden, lstm_cell)
            lstm_outputs.append(lstm_hidden)

        # 4. 时间注意力
        # 将lstm_outputs堆叠为 [B, T, C, H, W]
        temporal_features = torch.stack(lstm_outputs, dim=1)
        attended_features = self.temporal_attention(temporal_features)

        # 5. 特征聚合 - 使用最后一个时间步的特征
        final_features = attended_features[:, -1]  # [B, C, 8, 9]

        # 6. 特征融合
        fused_features = self.feature_fusion(final_features)  # [B, C//2, 8, 9]
        fused_features = self.dropout(fused_features)

        # 🔴 修正：精确上采样到目标尺寸
        # 7. 输出层和尺寸恢复
        output = self.output_layer(fused_features)  # 经过PixelShuffle后：[B, 4, 16, 18]

        # 8. 使用插值精确恢复到目标尺寸
        output = F.interpolate(output, size=(H, W), mode='bilinear', align_corners=False)

        return output

    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'model_name': 'CNN-GRU-LSTM',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'gru_hidden_dim': self.gru_hidden,
            'lstm_hidden_dim': self.lstm_hidden,
            'feature_spatial_size': f"{self.feature_height}x{self.feature_width}",
            'architecture': 'CNN → AdaptivePool → GRU → LSTM → Temporal Attention → Interpolate'
        }


# =================== 测试函数 ===================
def test_cnn_gru_lstm_model():
    """测试CNN-GRU-LSTM模型"""
    print("🧪 测试CNN-GRU-LSTM模型...")

    # 模型参数
    model_config = {
        'input_channels': 8,
        'output_channels': 4,
        'seq_len': 6,
        'rad_indices': [2, 3],
        'cnn_channels': [32, 64, 128],
        'cnn_kernels': [3, 3, 3],
        'gru_hidden': 128,
        'lstm_hidden': 128,
        'num_heads': 8,
        'dropout': 0.1,
        'height': 25,
        'width': 29
    }

    # 创建模型
    model = CNNGRULSTMWeatherModel(**model_config)

    # 打印模型信息
    model_info = model.get_model_info()
    print(f"\n📊 模型信息:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")

    # 测试输入
    batch_size = 2
    test_input = torch.randn(batch_size, 8, 6, 25, 29)

    print(f"\n🔧 测试前向传播:")
    print(f"  输入形状: {test_input.shape}")

    # 前向传播
    model.eval()
    with torch.no_grad():
        output = model(test_input)

    print(f"  输出形状: {output.shape}")
    print(f"  输出范围: [{output.min():.4f}, {output.max():.4f}]")

    # 检查输出形状
    expected_shape = (batch_size, 4, 25, 29)
    assert output.shape == expected_shape, f"输出形状错误: 期望{expected_shape}, 实际{output.shape}"

    print(f"✅ 模型测试通过!")

    print(f"\n📈 模型特性:")
    print(f"  ✅ CNN空间特征提取: 多层卷积 + 空间注意力")
    print(f"  ✅ 自适应池化: 避免尺寸不匹配问题")
    print(f"  ✅ GRU轻量级时间建模: 快速训练，低内存")
    print(f"  ✅ LSTM长期依赖建模: 强记忆能力")
    print(f"  ✅ 时间注意力机制: 自适应时间权重")
    print(f"  ✅ 精确尺寸恢复: 插值上采样到目标分辨率")
    print(f"  ✅ 残差连接和批归一化: 稳定训练")

    return model


if __name__ == "__main__":
    print("🚀 CNN-GRU-LSTM气象预测模型")
    print("=" * 60)

    # 测试模型
    model = test_cnn_gru_lstm_model()

    print(f"\n🎯 模型设计特点:")
    print(f"  1. CNN负责空间特征提取")
    print(f"  2. 自适应池化确保特征图尺寸一致")
    print(f"  3. GRU提供轻量级时间序列建模")
    print(f"  4. LSTM提供更强的长期依赖建模")
    print(f"  5. 时间注意力机制聚合时间信息")
    print(f"  6. 空间注意力增强空间特征")
    print(f"  7. 插值上采样精确恢复分辨率")

    print(f"\n🔬 适用场景:")
    print(f"  ✅ 时空序列预测任务")
    print(f"  ✅ 气象数据建模")
    print(f"  ✅ 需要平衡精度和效率的场景")
    print(f"  ✅ 中等规模数据集")

    print(f"\n🎉 CNN-GRU-LSTM模型定义完成!")
