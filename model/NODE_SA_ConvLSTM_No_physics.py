import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import math


class TemporalSelfAttention(nn.Module):
    """时间维度的Self-Attention机制"""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: List of hidden states [h_0, h_1, ..., h_t]
                          Each h_i has shape (batch, channels, height, width)
        Returns:
            attended_states: List of attended hidden states with same structure
        """
        if len(hidden_states) <= 1:
            return hidden_states

        # Stack hidden states: (batch, seq_len, channels, height, width)
        stacked = torch.stack(hidden_states, dim=1)
        batch_size, seq_len, channels, height, width = stacked.shape

        # Reshape for attention: (batch * height * width, seq_len, channels)
        reshaped = stacked.permute(0, 3, 4, 1, 2).contiguous()
        reshaped = reshaped.view(batch_size * height * width, seq_len, channels)

        # Compute Q, K, V
        Q = self.q_proj(reshaped)  # (batch*H*W, seq_len, hidden_dim)
        K = self.k_proj(reshaped)
        V = self.v_proj(reshaped)

        # Reshape for multi-head attention
        Q = Q.view(batch_size * height * width, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size * height * width, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size * height * width, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        attended = torch.matmul(attn_weights, V)

        # Reshape back
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch_size * height * width, seq_len, self.hidden_dim)
        attended = self.out_proj(attended)

        # Reshape to original format
        attended = attended.view(batch_size, height, width, seq_len, channels)
        attended = attended.permute(0, 3, 4, 1, 2).contiguous()

        # Convert back to list format
        attended_states = [attended[:, i] for i in range(seq_len)]

        return attended_states


class SpatialSelfAttention(nn.Module):
    """空间维度的Self-Attention机制"""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"

        self.q_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.k_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.v_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.out_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x):
        """
        Args:
            x: (batch, channels, height, width)
        Returns:
            attended_x: (batch, channels, height, width)
        """
        batch_size, channels, height, width = x.shape

        # Compute Q, K, V
        Q = self.q_conv(x)  # (batch, channels, height, width)
        K = self.k_conv(x)
        V = self.v_conv(x)

        # Reshape for attention: (batch, num_heads, head_dim, height*width)
        Q = Q.view(batch_size, self.num_heads, self.head_dim, height * width)
        K = K.view(batch_size, self.num_heads, self.head_dim, height * width)
        V = V.view(batch_size, self.num_heads, self.head_dim, height * width)

        # Compute attention scores
        scores = torch.matmul(Q.transpose(-2, -1), K) / self.scale  # (batch, num_heads, H*W, H*W)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        attended = torch.matmul(V, attn_weights.transpose(-2, -1))  # (batch, num_heads, head_dim, H*W)

        # Reshape back
        attended = attended.view(batch_size, channels, height, width)
        attended = self.out_conv(attended)

        return attended


class ConvLSTMCell(nn.Module):
    """ConvLSTM单元"""

    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            hidden_channels * 4,
            kernel_size,
            padding=padding
        )

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        conv_out = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_out, conv_out.size(1) // 4, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ODEFunc(nn.Module):
    """神经ODE函数"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim)
        )

    def forward(self, t, h):
        return self.net(h)


class ODEBlock(nn.Module):
    """神经ODE块"""

    def __init__(self, odefunc, integration_time=0.1):
        super().__init__()
        self.odefunc = odefunc
        self.integration_time = integration_time

    def forward(self, h):
        t = torch.tensor([0, self.integration_time]).float().to(h.device)
        return odeint(self.odefunc, h, t, method='euler', options={'step_size': 0.1})[1]


class StandardOutput(nn.Module):
    """
    消融实验3: 移除物理约束的普通输出层
    完全基于数据驱动，无任何物理先验约束
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, solar_mask=None):
        """
        纯数据驱动的前向传播
        移除所有物理约束：
        - 无辐射通道非负约束
        - 无太阳掩码约束
        - 完全依赖网络学习预测规律
        """
        return self.conv(x)


class NODESAConvLSTMNoPhysics(nn.Module):
    """
    消融实验3: NODE-SA-ConvLSTM (无物理约束)
    保留完整的NODE-SA-ConvLSTM架构，移除物理约束
    """

    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, ode_time=0.6, num_layers=8, num_heads=8, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 保留双注意力机制
        self.temporal_attention = TemporalSelfAttention(hidden_dim, num_heads, dropout)
        self.spatial_attention = SpatialSelfAttention(hidden_dim, num_heads, dropout)

        # 多层ConvLSTM+ODE定义
        self.convlstm_layers = nn.ModuleList()
        self.ode_blocks = nn.ModuleList()

        current_dim = input_channels
        for i in range(num_layers):
            convlstm = ConvLSTMCell(current_dim, hidden_dim)
            self.convlstm_layers.append(convlstm)
            self.ode_blocks.append(ODEBlock(ODEFunc(hidden_dim), integration_time=ode_time))
            current_dim = hidden_dim

        # 使用无物理约束的普通输出层
        self.output_layer = StandardOutput(hidden_dim, output_channels)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量，形状为 [B, 8, T, H, W]
        Returns:
            output: 预测结果，形状为 [B, 4, H, W]
        """
        # 输入形状 [B, 8, T, H, W]
        B, C_total, T, H, W = x.size()
        assert C_total == 8, f"输入通道数应为8，实际得到{C_total}"

        x = x.permute(0, 2, 1, 3, 4)  # [B,T,8,H,W]

        # 初始化隐状态
        hiddens = [
            (torch.zeros(B, self.hidden_dim, H, W).to(x.device),
             torch.zeros(B, self.hidden_dim, H, W).to(x.device))
            for _ in range(self.num_layers)
        ]
        all_hidden_states = [[] for _ in range(self.num_layers)]

        # 时间循环
        for t in range(T):
            xt = x[:, t]  # [B, C, H, W]

            # 逐层处理
            for layer_idx in range(self.num_layers):
                h, c = hiddens[layer_idx]
                h_new, c_new = self.convlstm_layers[layer_idx](xt, h, c)
                h_new = self.ode_blocks[layer_idx](h_new)
                h_new = self.spatial_attention(h_new)
                hiddens[layer_idx] = (h_new, c_new)
                all_hidden_states[layer_idx].append(h_new)
                xt = h_new

        # 应用时间注意力
        attended_states = self.temporal_attention(all_hidden_states[-1])
        final_hidden = attended_states[-1]

        # 使用无物理约束的输出层
        output = self.output_layer(final_hidden, None)

        return output  # [B, 4, H, W]


# 使用示例和测试代码
if __name__ == "__main__":
    # 模型参数
    model = NODESAConvLSTMNoPhysics(
        input_channels=8,
        hidden_dim=64,
        output_channels=4,
        seq_len=6,
        ode_time=0.6,
        num_layers=8,
        num_heads=8,
        dropout=0.1
    )

    # 测试输入
    batch_size = 2
    seq_len = 6
    height, width = 64, 64
    test_input = torch.randn(batch_size, 8, seq_len, height, width)

    print("NODE-SA-ConvLSTM (无物理约束) 消融实验模型")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"输入形状: {test_input.shape}")

    # 前向传播测试
    with torch.no_grad():
        output = model(test_input)
        print(f"输出形状: {output.shape}")
        print("模型运行正常！")

    # 检查输出特性（无物理约束）
    rad_channels = [2, 3]  # 假设的辐射通道
    if rad_channels:
        rad_outputs = output[:, rad_channels]
        print(f"辐射通道输出范围: [{rad_outputs.min().item():.4f}, {rad_outputs.max().item():.4f}]")

        # 检查是否存在负值（在无物理约束下可能出现）
        negative_count = (rad_outputs < 0).sum().item()
        total_count = rad_outputs.numel()
        if negative_count > 0:
            print(f"✗ 辐射通道存在 {negative_count}/{total_count} 个负值 ({100 * negative_count / total_count:.1f}%)")
            print("  这说明移除物理约束后，模型可能输出不符合物理规律的值")
        else:
            print("○ 辐射通道暂无负值，但无物理约束保证")

    # 架构验证
    print("✓ 时间注意力机制已启用")
    print("✓ 空间注意力机制已启用")
    print("✓ ODE组件已启用")
    print("✗ 物理约束已完全移除 - 纯数据驱动模式")

    # 比较说明
    print("\n模型特点:")
    print("• 保留完整的NODE-SA-ConvLSTM架构")
    print("• 移除所有物理先验知识和约束")
    print("• 完全依赖数据学习预测规律")
    print("• 可能产生不符合物理规律的输出")