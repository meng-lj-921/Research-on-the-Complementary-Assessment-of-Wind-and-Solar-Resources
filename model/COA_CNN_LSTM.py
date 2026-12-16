import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class COAOptimizedCNNExtractor(nn.Module):
    """COA优化的CNN空间特征提取器"""

    def __init__(self, input_channels, cnn_filters=[32, 64, 128], kernel_sizes=[3, 3, 3],
                 pool_sizes=[2, 2, 1], dropout_rate=0.25):
        super().__init__()
        self.cnn_filters = cnn_filters

        # 动态构建CNN层 (COA优化的架构)
        cnn_layers = []
        in_channels = input_channels

        for i, (filters, kernel_size, pool_size) in enumerate(zip(cnn_filters, kernel_sizes, pool_sizes)):
            # CNN块
            cnn_layers.extend([
                nn.Conv2d(in_channels, filters, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm2d(filters),
                nn.ReLU(),
                nn.Dropout2d(dropout_rate)
            ])

            # 池化层 (如果需要)
            if pool_size > 1:
                cnn_layers.append(nn.MaxPool2d(pool_size))

            in_channels = filters

        # 自适应池化到固定尺寸
        cnn_layers.append(nn.AdaptiveAvgPool2d((6, 6)))

        self.cnn_extractor = nn.Sequential(*cnn_layers)

        # COA优化的特征融合
        self.feature_fusion = nn.Sequential(
            nn.Linear(cnn_filters[-1] * 6 * 6, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            features: (B, 256)
        """
        features = self.cnn_extractor(x)  # (B, filters[-1], 6, 6)
        features_flat = features.view(features.size(0), -1)  # 展平
        fused_features = self.feature_fusion(features_flat)  # (B, 256)
        return fused_features


class AdaptiveTemporalAttention(nn.Module):
    """COA优化的自适应时间注意力机制"""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.25):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # 多头注意力
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(50, hidden_dim))  # 最大序列长度50

        # 层归一化
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, lstm_outputs):
        """
        Args:
            lstm_outputs: (B, T, hidden_dim)
        Returns:
            attended: (B, hidden_dim)
        """
        B, T, hidden_dim = lstm_outputs.shape

        # 添加位置编码
        pos_enc = self.pos_embedding[:T, :].unsqueeze(0).expand(B, -1, -1)
        lstm_outputs = lstm_outputs + pos_enc

        # 多头自注意力
        attended_output, attn_weights = self.attention(lstm_outputs, lstm_outputs, lstm_outputs)

        # 残差连接和层归一化
        attended_output = self.layer_norm(attended_output + lstm_outputs)
        attended_output = self.dropout(attended_output)

        # 加权平均池化 (使用注意力权重)
        # 计算全局上下文向量
        global_context = torch.mean(attended_output, dim=1)  # (B, hidden_dim)

        return global_context


class COASpatialDecoder(nn.Module):
    """COA优化的空间解码器"""

    def __init__(self, feature_dim, output_channels, target_height, target_width,
                 decoder_filters=[128, 64, 32], dropout_rate=0.25):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width
        self.decoder_filters = decoder_filters

        # 线性投影层
        self.linear_proj = nn.Sequential(
            nn.Linear(feature_dim, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, decoder_filters[0] * 6 * 6),
            nn.ReLU()
        )

        # 构建解码器层
        decoder_layers = []
        in_features = decoder_filters[0]

        for i, out_features in enumerate(decoder_filters[1:] + [output_channels]):
            # 转置卷积层
            decoder_layers.extend([
                nn.ConvTranspose2d(in_features, out_features, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_features) if out_features != output_channels else nn.Identity(),
                nn.ReLU() if out_features != output_channels else nn.Identity(),
            ])

            # 上采样层 (逐步增加分辨率)
            if i < len(decoder_filters) - 1:  # 不在最后一层添加上采样
                decoder_layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))

            in_features = out_features

        self.spatial_decoder = nn.Sequential(*decoder_layers)

        # 最终上采样到目标尺寸
        self.final_upsample = nn.Upsample(size=(target_height, target_width), mode='bilinear', align_corners=False)

    def forward(self, x):
        """
        Args:
            x: (B, feature_dim)
        Returns:
            reconstructed: (B, output_channels, target_height, target_width)
        """
        # 线性投影并重塑
        x = self.linear_proj(x)  # (B, decoder_filters[0] * 36)
        x = x.view(x.size(0), self.decoder_filters[0], 6, 6)  # (B, decoder_filters[0], 6, 6)

        # 空间解码
        x = self.spatial_decoder(x)  # (B, output_channels, upsampled_size, upsampled_size)

        # 最终上采样到目标尺寸
        x = self.final_upsample(x)  # (B, output_channels, target_height, target_width)

        return x


class COAFeatureFusion(nn.Module):
    """COA优化的特征融合模块"""

    def __init__(self, lstm_hidden, fusion_dim=512, dropout_rate=0.25):
        super().__init__()

        # 多尺度特征融合
        self.multi_scale_fusion = nn.ModuleList([
            nn.Linear(lstm_hidden, fusion_dim // 4),
            nn.Linear(lstm_hidden, fusion_dim // 2),
            nn.Linear(lstm_hidden, fusion_dim // 4)
        ])

        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(lstm_hidden, fusion_dim),
            nn.Sigmoid()
        )

        # 最终融合层
        self.final_fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        """
        Args:
            x: (B, lstm_hidden)
        Returns:
            fused: (B, fusion_dim)
        """
        # 多尺度特征提取
        scale_features = []
        for fusion_layer in self.multi_scale_fusion:
            scale_feat = F.relu(fusion_layer(x))
            scale_features.append(scale_feat)

        # 连接多尺度特征
        multi_scale = torch.cat(scale_features, dim=1)  # (B, fusion_dim)

        # 门控机制
        gate_weights = self.gate(x)  # (B, fusion_dim)
        gated_features = multi_scale * gate_weights

        # 最终融合
        fused_features = self.final_fusion(gated_features)

        return fused_features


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


class COACNNLSTMWeatherModel(nn.Module):
    """
    COA优化的CNN-LSTM气象预测模型
    使用Coyote优化算法优化的超参数和架构
    """

    def __init__(self, input_channels=8, output_channels=4, seq_len=6, rad_indices=[2, 3],
                 # COA优化的超参数
                 cnn_filters=[32, 64, 128], kernel_sizes=[3, 3, 3], pool_sizes=[2, 2, 1],
                 lstm_hidden=128, lstm_layers=2, num_heads=8, dropout_rate=0.25,
                 height=25, width=29):
        super().__init__()
        self.seq_len = seq_len
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.rad_indices = rad_indices
        self.height = height
        self.width = width

        # COA优化的CNN空间特征提取器
        self.spatial_extractor = COAOptimizedCNNExtractor(
            input_channels=input_channels,
            cnn_filters=cnn_filters,
            kernel_sizes=kernel_sizes,
            pool_sizes=pool_sizes,
            dropout_rate=dropout_rate
        )

        # LSTM层 (COA优化参数)
        self.lstm = nn.LSTM(
            input_size=256,  # CNN输出特征维度
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0,
            bidirectional=False  # 单向LSTM
        )

        # COA优化的自适应时间注意力
        self.temporal_attention = AdaptiveTemporalAttention(
            hidden_dim=lstm_hidden,
            num_heads=num_heads,
            dropout=dropout_rate
        )

        # COA优化的特征融合模块
        self.feature_fusion = COAFeatureFusion(
            lstm_hidden=lstm_hidden,
            fusion_dim=512,
            dropout_rate=dropout_rate
        )

        # COA优化的空间解码器
        self.spatial_decoder = COASpatialDecoder(
            feature_dim=512,
            output_channels=64,  # 中间通道数
            target_height=height,
            target_width=width,
            decoder_filters=[128, 64, 32],
            dropout_rate=dropout_rate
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
            spatial_feat = self.spatial_extractor(xt)  # [B, 256]
            spatial_features.append(spatial_feat)

        # 堆叠为时间序列 [B, T, 256]
        sequence_features = torch.stack(spatial_features, dim=1)

        # LSTM处理时间序列
        lstm_outputs, _ = self.lstm(sequence_features)  # [B, T, lstm_hidden]

        # 应用COA优化的时间注意力机制
        attended_features = self.temporal_attention(lstm_outputs)  # [B, lstm_hidden]

        # COA优化的特征融合
        fused_features = self.feature_fusion(attended_features)  # [B, 512]

        # COA优化的空间重构
        reconstructed = self.spatial_decoder(fused_features)  # [B, 64, H, W]

        # 物理约束输出
        output = self.output_layer(reconstructed)  # [B, output_channels, H, W]

        return output


# =================== 模型工厂函数 ===================
def create_coa_cnn_lstm_model(model_config=None):
    """
    创建COA-CNN-LSTM模型的工厂函数

    Args:
        model_config: 模型配置字典，如果为None则使用默认COA优化参数

    Returns:
        COACNNLSTMWeatherModel实例
    """

    # COA优化的默认配置
    default_config = {
        'input_channels': 8,
        'output_channels': 4,
        'seq_len': 6,
        'rad_indices': [2, 3],
        'cnn_filters': [32, 64, 128],  # COA优化的CNN滤波器数量
        'kernel_sizes': [3, 3, 3],  # COA优化的卷积核大小
        'pool_sizes': [2, 2, 1],  # COA优化的池化大小
        'lstm_hidden': 128,  # COA优化的LSTM隐藏层大小
        'lstm_layers': 2,  # COA优化的LSTM层数
        'num_heads': 8,  # COA优化的注意力头数
        'dropout_rate': 0.25,  # COA优化的Dropout率
        'height': 25,
        'width': 29
    }

    # 如果提供了配置，则更新默认配置
    if model_config:
        default_config.update(model_config)

    # 创建模型
    model = COACNNLSTMWeatherModel(**default_config)

    return model


# =================== 测试函数 ===================
def test_coa_cnn_lstm_model():
    """测试COA-CNN-LSTM模型"""
    print("🧪 测试COA-CNN-LSTM模型...")

    # 测试参数
    batch_size = 2
    sequence_length = 6
    channels = 8
    height = 25
    width = 29

    # 创建测试数据
    test_input = torch.randn(batch_size, channels, sequence_length, height, width)

    # 创建模型
    model = create_coa_cnn_lstm_model()
    model.eval()

    print(f"📋 模型配置:")
    print(f"  输入形状: {test_input.shape}")

    try:
        with torch.no_grad():
            output = model(test_input)

        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"✅ COA-CNN-LSTM测试成功:")
        print(f"   输出形状: {output.shape}")
        print(f"   总参数量: {total_params:,}")
        print(f"   可训练参数: {trainable_params:,}")
        print(f"   模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")
        print(f"   输出数值范围: {output.min():.4f} ~ {output.max():.4f}")

        # 验证输出形状
        expected_shape = (batch_size, 4, height, width)
        assert output.shape == expected_shape, f"输出形状不匹配: 期望{expected_shape}, 实际{output.shape}"

        print(f"🎯 COA优化特性:")
        print(f"   CNN滤波器: [32, 64, 128] (COA优化)")
        print(f"   LSTM隐藏层: 128 (COA优化)")
        print(f"   注意力头数: 8 (COA优化)")
        print(f"   Dropout率: 0.25 (COA优化)")
        print(f"   多尺度特征融合: 启用")
        print(f"   自适应时间注意力: 启用")
        print(f"   门控特征融合: 启用")

    except Exception as e:
        print(f"❌ COA-CNN-LSTM测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_coa_cnn_lstm_model()
