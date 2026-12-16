import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EfficientTemporalAttention(nn.Module):
    """高效的时间注意力机制"""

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

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: List of [h_0, h_1, ..., h_t], each (B, C, H, W)
        """
        if len(hidden_states) <= 1:
            return hidden_states

        # Stack: (B, T, C, H, W)
        stacked = torch.stack(hidden_states, dim=1)
        B, T, C, H, W = stacked.shape

        # 全局平均池化降维: (B, T, C)
        pooled = F.adaptive_avg_pool2d(stacked.view(B * T, C, H, W), 1).squeeze(-1).squeeze(-1)
        pooled = pooled.view(B, T, C)

        # 计算时间注意力
        Q = self.q_proj(pooled).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(pooled).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(pooled).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attended = torch.matmul(attn_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(B, T, C)
        attended = self.out_proj(attended)

        # 广播回原始尺寸
        attended = attended.unsqueeze(-1).unsqueeze(-1).expand(B, T, C, H, W)

        # 加权原始特征
        weights = F.softmax(attended.mean(dim=[3, 4]), dim=1).unsqueeze(-1).unsqueeze(-1)
        weighted_states = []
        for t in range(T):
            weighted = hidden_states[t] * weights[:, t]
            weighted_states.append(weighted)

        return weighted_states


class EfficientSpatialAttention(nn.Module):
    """高效的空间注意力机制"""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # 使用1x1卷积而不是全连接层
        self.qkv_conv = nn.Conv2d(hidden_dim, hidden_dim * 3, 1)
        self.out_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # 计算Q,K,V
        qkv = self.qkv_conv(x)  # (B, 3*C, H, W)
        q, k, v = torch.chunk(qkv, 3, dim=1)  # 每个都是(B, C, H, W)

        # 降采样以减少计算量
        if H > 32 or W > 32:
            q = F.adaptive_avg_pool2d(q, (min(H, 32), min(W, 32)))
            k = F.adaptive_avg_pool2d(k, (min(H, 32), min(W, 32)))
            v_pooled = F.adaptive_avg_pool2d(v, (min(H, 32), min(W, 32)))
        else:
            v_pooled = v

        # 简化的空间注意力
        q_flat = q.view(B, C, -1)  # (B, C, H'*W')
        k_flat = k.view(B, C, -1)  # (B, C, H'*W')

        # 计算注意力权重
        attn = torch.matmul(q_flat.transpose(-2, -1), k_flat) / math.sqrt(C)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 应用注意力到原始特征
        v_flat = v.view(B, C, -1)
        attended = torch.matmul(v_flat, attn.transpose(-2, -1))
        attended = attended.view(B, C, H, W)

        return self.out_conv(attended) + x  # 残差连接


class ConvLSTMCell(nn.Module):
    """ConvLSTM单元"""

    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            hidden_channels * 4,
            kernel_size,
            padding=padding,
            bias=True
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


class SAConvLSTM(nn.Module):
    """
    优化的SA-ConvLSTM模型
    """

    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, rad_indices=[2, 3], num_layers=4, num_heads=8, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rad_indices = rad_indices

        # 注意力机制 - 只在需要时使用
        self.temporal_attention = EfficientTemporalAttention(hidden_dim, num_heads, dropout)
        self.spatial_attention = EfficientSpatialAttention(hidden_dim, num_heads, dropout)

        # ConvLSTM层
        self.convlstm_layers = nn.ModuleList()
        self.convlstm_layers.append(ConvLSTMCell(input_channels, hidden_dim))
        for _ in range(num_layers - 1):
            self.convlstm_layers.append(ConvLSTMCell(hidden_dim, hidden_dim))

        self.output_layer = PhysicsInformedOutput(hidden_dim, output_channels, rad_indices)

    def forward(self, x):
        """
        Args:
            x: 输入张量，形状为 [B, 8, T, H, W]
        Returns:
            output: 预测结果，形状为 [B, 4, H, W]
        """
        B, C_total, T, H, W = x.size()
        x = x.permute(0, 2, 1, 3, 4)  # [B, T, 8, H, W]

        # 初始化隐状态
        hiddens = []
        for i in range(self.num_layers):
            h = torch.zeros(B, self.hidden_dim, H, W, device=x.device)
            c = torch.zeros(B, self.hidden_dim, H, W, device=x.device)
            hiddens.append((h, c))

        all_hidden_states = []

        # 时间循环
        for t in range(T):
            xt = x[:, t]  # [B, C, H, W]

            # 逐层处理
            for layer_idx in range(self.num_layers):
                h, c = hiddens[layer_idx]
                h_new, c_new = self.convlstm_layers[layer_idx](xt, h, c)

                # 只在最后一层应用空间注意力
                if layer_idx == self.num_layers - 1:
                    h_new = self.spatial_attention(h_new)

                hiddens[layer_idx] = (h_new, c_new)
                xt = h_new

            all_hidden_states.append(xt)

        # 只在最后应用时间注意力
        attended_states = self.temporal_attention(all_hidden_states)
        final_hidden = attended_states[-1]

        # 物理约束输出
        output = self.output_layer(final_hidden)

        return output