import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from typing import Optional


class GPUOptimizedMambaBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 dt_rank: str = "auto",
                 dt_min: float = 0.001,
                 dt_max: float = 0.1,
                 dt_init: str = "random",
                 dt_scale: float = 1.0,
                 bias: bool = False,
                 conv_bias: bool = True):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        if dt_rank == "auto":
            self.dt_rank = math.ceil(self.d_model / 16)
        else:
            self.dt_rank = dt_rank

        # 输入投影
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)

        # 卷积层
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=conv_bias,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        # SSM参数
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # 初始化dt参数
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_min)
        inv_dt = dt + torch.log1p(-torch.exp(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # A参数
        A = repeat(torch.arange(1, self.d_state + 1), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A))

        # D参数
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def forward(self, x):
        B, L, D = x.shape

        # 输入投影和分支
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        # 卷积
        x = rearrange(x, "b l d -> b d l")
        x = self.conv1d(x)[:, :, :L]
        x = rearrange(x, "b d l -> b l d")

        # 激活
        x = F.silu(x)

        # GPU优化的选择性扫描
        y = self.gpu_optimized_selective_scan(x)

        # 门控
        y = y * F.silu(z)

        # 输出投影
        output = self.out_proj(y)

        return output

    def gpu_optimized_selective_scan(self, u):
        """GPU优化的选择性扫描"""
        B, L, D = u.shape

        # 计算delta, B, C
        x_dbl = self.x_proj(u)
        delta, B_param, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        # 计算delta
        delta = F.softplus(self.dt_proj(delta))

        # 获取A
        A = -torch.exp(self.A_log.float())

        # 并行扫描
        y = self._parallel_scan(u, delta, A, B_param, C, self.D)

        return y

    def _parallel_scan(self, u, delta, A, B, C, D):
        """并行扫描算法"""
        B_batch, L, D_inner = u.shape
        _, _, D_state = B.shape

        # 预计算离散化参数
        deltaA = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
        deltaB_u = torch.einsum("bld,bln->bldn", delta, B) * u.unsqueeze(-1)

        # 分块处理
        chunk_size = min(32, L)  # 减小chunk_size以减少内存使用
        num_chunks = (L + chunk_size - 1) // chunk_size

        # 预分配输出
        ys = torch.zeros((B_batch, L, D_inner), device=u.device, dtype=u.dtype)

        # 初始状态
        x_state = torch.zeros((B_batch, D_inner, D_state), device=u.device, dtype=u.dtype)

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, L)
            chunk_len = end_idx - start_idx

            # 批量处理chunk
            for i in range(chunk_len):
                idx = start_idx + i
                x_state = deltaA[:, idx] * x_state + deltaB_u[:, idx]
                y = torch.einsum("bdn,bn->bd", x_state, C[:, idx])
                ys[:, idx] = y

        # 添加跳跃连接
        ys = ys + u * D.unsqueeze(0).unsqueeze(0)

        return ys


class RMSNorm(nn.Module):
    """RMS归一化"""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return output


class SpatialEmbedding(nn.Module):
    """空间嵌入层"""

    def __init__(self, input_channels, d_model, height, width):
        super().__init__()
        self.height = height
        self.width = width
        self.input_channels = input_channels
        self.d_model = d_model

        # 空间特征提取
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(input_channels, d_model // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, d_model, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, height * width, d_model))

    def forward(self, x):
        B, C, H, W = x.shape

        # 空间特征提取
        spatial_features = self.spatial_conv(x)

        # 重塑为序列
        spatial_seq = rearrange(spatial_features, 'b d h w -> b (h w) d')

        # 添加位置编码
        spatial_seq = spatial_seq + self.pos_embedding

        return spatial_seq


class GPUOptimizedMambaWeatherModel(nn.Module):
    """Mamba气象预测模型"""

    def __init__(self,
                 input_channels=8,
                 output_channels=4,
                 seq_len=6,
                 rad_indices=[2, 3],
                 # Mamba参数
                 d_model=256,
                 n_layers=6,
                 d_state=16,
                 d_conv=4,
                 expand=2,
                 # 通用参数
                 dropout=0.1,
                 height=25,
                 width=29):
        super().__init__()

        self.input_channels = input_channels
        self.output_channels = output_channels
        self.seq_len = seq_len
        self.d_model = d_model
        self.height = height
        self.width = width
        self.rad_indices = rad_indices
        self.n_layers = n_layers

        # 空间嵌入
        self.spatial_embedding = SpatialEmbedding(input_channels, d_model, height, width)

        # 时间嵌入
        self.temporal_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))

        # GPU优化的Mamba层
        self.mamba_layers = nn.ModuleList([
            GPUOptimizedMambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand
            ) for _ in range(n_layers)
        ])

        # 层归一化
        self.norm_layers = nn.ModuleList([
            RMSNorm(d_model) for _ in range(n_layers)
        ])

        # 最终归一化
        self.final_norm = RMSNorm(d_model)

        # 时间聚合
        self.temporal_aggregation = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        # 空间重构
        self.spatial_reconstruction = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 4, output_channels)
        )

        self.dropout = nn.Dropout(dropout)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: [B, C=8, T=6, H=25, W=29]
        B, C, T, H, W = x.size()

        # 🔴 修正：简化时间处理，避免复杂的分组操作
        # 处理每个时间步
        temporal_features = []

        for t in range(T):
            spatial_seq = self.spatial_embedding(x[:, :, t])  # [B, H*W, d_model]
            temporal_features.append(spatial_seq)

        # 堆叠时间特征 [B, T, H*W, d_model]
        temporal_seq = torch.stack(temporal_features, dim=1)

        # 🔴 修正：重塑为更简单的格式，避免view错误
        B, T, HW, D = temporal_seq.shape

        # 每次只处理一小部分空间位置
        spatial_outputs = []
        batch_size = 32  # 每批处理32个空间位置

        for start_idx in range(0, HW, batch_size):
            end_idx = min(start_idx + batch_size, HW)

            # 提取当前批次的空间位置 [B, T, batch_size, D]
            batch_temporal = temporal_seq[:, :, start_idx:end_idx, :].contiguous()

            # 重塑为 [B*batch_size, T, D] 用于Mamba处理
            batch_size_actual = end_idx - start_idx
            mamba_input = batch_temporal.reshape(B * batch_size_actual, T, D)

            # 添加时间位置编码
            mamba_input = mamba_input + self.temporal_embedding

            # Mamba处理
            x_mamba = mamba_input
            for mamba_layer, norm_layer in zip(self.mamba_layers, self.norm_layers):
                residual = x_mamba
                x_mamba = norm_layer(x_mamba)
                x_mamba = mamba_layer(x_mamba) + residual
                x_mamba = self.dropout(x_mamba)

            # 最终归一化
            x_mamba = self.final_norm(x_mamba)

            # 时间聚合
            aggregated, _ = self.temporal_aggregation(x_mamba, x_mamba, x_mamba)
            final_features = aggregated[:, -1, :]  # 取最后一个时间步

            # 重塑回 [B, batch_size, D]
            final_features = final_features.reshape(B, batch_size_actual, D)
            spatial_outputs.append(final_features)

        # 合并所有批次的输出 [B, H*W, D]
        final_features = torch.cat(spatial_outputs, dim=1)

        # 空间重构
        output_seq = self.spatial_reconstruction(final_features)  # [B, H*W, output_channels]

        # 重塑为空间格式
        output = output_seq.view(B, H, W, self.output_channels)
        output = output.permute(0, 3, 1, 2)  # [B, output_channels, H, W]

        return output

    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        return {
            'model_name': 'GPU-Optimized-Mamba-Weather',
            'total_parameters': total_params,
            'trainable_parameters': total_params,
            'input_channels': self.input_channels,
            'output_channels': self.output_channels,
            'd_model': self.d_model,
            'n_layers': self.n_layers,
            'sequence_length': self.seq_len,
            'spatial_size': f"{self.height}x{self.width}",
            'architecture': 'Spatial Embedding → GPU-Optimized Mamba → Batch Temporal Aggregation → Spatial Reconstruction'
        }


# 测试函数
def test_gpu_optimized_mamba():
    print("🧪 测试GPU优化Mamba模型...")

    model = GPUOptimizedMambaWeatherModel(
        input_channels=8,
        output_channels=4,
        seq_len=6,
        d_model=256,
        n_layers=6,
        height=25,
        width=29
    )

    model_info = model.get_model_info()
    print(f"\n📊 模型信息:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")

    # 测试
    test_input = torch.randn(2, 8, 6, 25, 29)
    print(f"\n🔧 测试前向传播:")
    print(f"  输入形状: {test_input.shape}")

    with torch.no_grad():
        output = model(test_input)

    print(f"  输出形状: {output.shape}")
    print(f"  输出范围: [{output.min():.4f}, {output.max():.4f}]")

    # 检查输出形状
    expected_shape = (2, 4, 25, 29)
    assert output.shape == expected_shape, f"输出形状错误: 期望{expected_shape}, 实际{output.shape}"

    print(f"✅ GPU优化Mamba测试通过!")

    return model


if __name__ == "__main__":
    test_gpu_optimized_mamba()
