import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import math


class ConvLSTMCell(nn.Module):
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
    def __init__(self, odefunc, integration_time=0.1):
        super().__init__()
        self.odefunc = odefunc
        self.integration_time = integration_time

    def forward(self, h):
        t = torch.tensor([0, self.integration_time]).float().to(h.device)
        return odeint(self.odefunc, h, t, method='euler', options={'step_size': 0.1})[1]


class PhysicsInformedOutput(nn.Module):
    def __init__(self, in_channels, out_channels, rad_indices=None):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.rad_indices = rad_indices if rad_indices is not None else []
        self.rad_activation = nn.ReLU()  # 确保辐射通道输出非负值

    def forward(self, x, solar_mask=None):
        x = self.conv(x)

        # 使用ReLU确保辐射通道非负
        if self.rad_indices:
            x[:, self.rad_indices] = self.rad_activation(x[:, self.rad_indices])

        # 如果提供了太阳掩码，则应用到辐射通道
        if solar_mask is not None and self.rad_indices:
            # 扩展掩码维度以匹配输出
            mask = solar_mask.unsqueeze(1)  # [B,1,H,W]

            # 对每个辐射通道应用掩码
            for idx in self.rad_indices:
                channel_mask = mask.expand(-1, 1, -1, -1)  # 只扩展为单通道
                x[:, idx:idx + 1] = x[:, idx:idx + 1] * channel_mask

        return x


class NoAttentionODEConvLSTM(nn.Module):
    """
    消融实验：无注意力机制的ODE-ConvLSTM模型
    移除了时间注意力和空间注意力，测试注意力机制的重要性
    """

    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, rad_indices=[2, 3], ode_time=0.6, num_layers=8, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rad_indices = rad_indices

        # 🔴 关键变化：完全移除注意力机制
        # 移除了 TemporalSelfAttention 和 SpatialSelfAttention
        print("⚠️  注意力机制已完全移除 - 这是消融实验模型")

        # 多层ConvLSTM+ODE定义
        self.convlstm_layers = nn.ModuleList()
        self.ode_blocks = nn.ModuleList()

        current_dim = input_channels  # 使用实际特征通道数
        for i in range(num_layers):
            convlstm = ConvLSTMCell(current_dim, hidden_dim)
            self.convlstm_layers.append(convlstm)
            self.ode_blocks.append(ODEBlock(ODEFunc(hidden_dim), integration_time=ode_time))
            current_dim = hidden_dim

        self.output_layer = PhysicsInformedOutput(hidden_dim, output_channels, rad_indices)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入张量，形状为 [B, 8, T, H, W]
        Returns:
            output: 预测结果，形状为 [B, 4, H, W]
        """
        # 输入形状应为 [B, 8, T, H, W]
        B, C_total, T, H, W = x.size()
        assert C_total == 8, f"输入通道数应为8，实际得到{C_total}"
        assert T == self.seq_len, f"序列长度应为{self.seq_len}，实际得到{T}"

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

                # ConvLSTM步骤
                h_new, c_new = self.convlstm_layers[layer_idx](xt, h, c)

                # ODE积分步骤
                h_new = self.ode_blocks[layer_idx](h_new)

                # 🔴 关键变化：移除空间注意力
                # 原代码：if self.use_spatial_attn: h_new = self.spatial_attention(h_new)

                hiddens[layer_idx] = (h_new, c_new)
                all_hidden_states[layer_idx].append(h_new)
                xt = h_new

        # 🔴 关键变化：移除时间注意力，直接使用最后一个时间步的隐状态
        # 原代码：
        # if self.use_temporal_attn:
        #     attended_states = self.temporal_attention(all_hidden_states[-1])
        #     final_hidden = attended_states[-1]
        # else:
        #     final_hidden = all_hidden_states[-1][-1]

        final_hidden = all_hidden_states[-1][-1]  # 使用最后一层最后一个时间步的隐状态

        # 物理约束输出
        output = self.output_layer(final_hidden, None)

        return output  # [B, 4, H, W]


# 使用示例和测试代码
if __name__ == "__main__":
    # 模型参数
    model = NoAttentionODEConvLSTM(
        input_channels=8,
        hidden_dim=64,
        output_channels=4,
        seq_len=6,
        rad_indices=[2, 3],
        ode_time=0.6,
        num_layers=8,
        dropout=0.1
    )

    # 测试输入
    batch_size = 2
    seq_len = 6
    height, width = 64, 64
    test_input = torch.randn(batch_size, 8, seq_len, height, width)

    print("无注意力机制的ODE-ConvLSTM消融实验模型")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"输入形状: {test_input.shape}")

    # 前向传播测试
    with torch.no_grad():
        output = model(test_input)
        print(f"输出形状: {output.shape}")
        print("模型运行正常！")

    # 架构验证
    print("\n模型架构验证:")
    print("✓ ConvLSTM已启用")
    print("✓ ODE连续时间建模已启用")
    print("✗ 时间注意力机制已移除")
    print("✗ 空间注意力机制已移除")
    print("✓ 物理约束已启用")

    # 比较说明
    print("\n消融实验特点:")
    print("• 保留ConvLSTM的时序状态管理")
    print("• 保留ODE的连续时间建模")
    print("• 移除所有注意力机制")
    print("• 测试注意力机制在时空建模中的重要性")
    print("• 验证注意力机制对模型性能的贡献")
