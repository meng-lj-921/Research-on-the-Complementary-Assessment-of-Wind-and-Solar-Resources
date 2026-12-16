import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import math


class TemporalSelfAttention(nn.Module):
    """
    时间维度的Self-Attention机制
    """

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
    """
    空间维度的Self-Attention机制
    """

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


class ODESAConvLSTM(nn.Module):
    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, rad_indices=[2, 3], ode_time=0.6, num_layers=8, num_heads=8, use_temporal_attn=True, use_spatial_attn=True, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rad_indices = rad_indices
        self.use_temporal_attn = use_temporal_attn
        self.use_spatial_attn = use_spatial_attn
        if use_temporal_attn:
            self.temporal_attention = TemporalSelfAttention(hidden_dim, num_heads, dropout)
        if use_spatial_attn:
            self.spatial_attention = SpatialSelfAttention(hidden_dim, num_heads, dropout)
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

    # 修改后
    def forward(self, x):
        # 输入形状应为 [B, 8, T, H, W]
        B, C_total, T, H, W = x.size()
        assert C_total == 8, f"输入通道数应为8，实际得到{C_total}"

        x = x.permute(0, 2, 1, 3, 4)  # [B,T,8,H,W]

        hiddens = [
            (torch.zeros(B, self.hidden_dim, H, W).to(x.device),
             torch.zeros(B, self.hidden_dim, H, W).to(x.device))
            for _ in range(self.num_layers)
        ]
        all_hidden_states = [[]for _ in range(self.num_layers)]
        # 时间循环
        for t in range(T):
            xt = x[:, t]  # [B, C, H, W]

            # 逐层处理
            for layer_idx in range(self.num_layers):
                h, c = hiddens[layer_idx]
                h_new, c_new = self.convlstm_layers[layer_idx](xt, h, c)
                h_new = self.ode_blocks[layer_idx](h_new)
                if self.use_spatial_attn:
                    h_new = self.spatial_attention(h_new)
                hiddens[layer_idx] = (h_new, c_new)
                all_hidden_states[layer_idx].append(h_new)
                xt = h_new
        if self.use_temporal_attn:
            attended_states = self.temporal_attention(all_hidden_states[-1])
            final_hidden = attended_states[-1]
        else:
            final_hidden = all_hidden_states[-1][-1]
        # 物理约束输出
        output = self.output_layer(final_hidden, None)

        return output  # [B, 4, H, W]