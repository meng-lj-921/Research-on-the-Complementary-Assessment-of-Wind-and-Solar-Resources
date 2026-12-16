import os                              # 操作系统接口（路径拼接、目录创建等）
import platform                       # 获取当前操作系统信息，用于自动配置 num_workers
import numpy as np                    # 数值计算库，用于数组操作与指标统计
import torch                          # PyTorch 深度学习框架
import torch.nn as nn                 # 神经网络模块（层定义、损失函数等）
import torch.optim as optim           # 优化器（AdamW）
from torch.utils.data import DataLoader, Dataset  # 数据集基类与批次加载器
import matplotlib.pyplot as plt       # 绘图库（当前未显式使用，预留可视化接口）
import time                           # 计时，用于统计训练耗时
from tqdm import tqdm                 # 进度条，直观展示训练/验证进度
import json                           # JSON 序列化，用于保存训练历史
import torch.nn.functional as F       # 无状态函数式接口（mse_loss、softmax 等）
from sklearn.metrics import mean_absolute_error, mean_squared_error  # 评估指标计算
import warnings                       # 警告过滤，抑制无关的 UserWarning

warnings.filterwarnings('ignore')     # 屏蔽所有运行时警告，保持日志简洁

import math                           # 数学函数（sqrt，用于注意力缩放因子）
from torchdiffeq import odeint        # 常微分方程（ODE）数值求解器（Neural ODE 核心依赖）

# Windows 下多进程 DataLoader 会死锁，强制设为 0；Linux/Mac 可开启多进程加速
NUM_WORKERS = 0 if platform.system() == 'Windows' else 4
print(f"🖥️  操作系统: {platform.system()} | DataLoader num_workers: {NUM_WORKERS}")


# =================== 模型定义 ===================

class SimpleODEFunc(nn.Module):
    """
    Neural ODE 的动力学函数 f(t, h)，即 dh/dt = f(t, h)。
    以当前隐藏状态 h 为输入，输出隐藏状态的变化率（导数）。
    使用两层卷积 + GroupNorm + Tanh 保证输出有界，防止 ODE 求解器发散。
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim   # 隐藏状态通道数，与 ConvLSTM 保持一致

        self.ode_net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),            # 降维卷积，提取局部空间特征
            nn.GroupNorm(max(1, hidden_dim // 16), hidden_dim // 2),         # 组归一化，稳定 ODE 训练
            nn.SiLU(inplace=True),                                           # Swish 激活（比 ReLU 更平滑，适合 ODE 场景）
            nn.Conv2d(hidden_dim // 2, hidden_dim, 3, padding=1),            # 升维卷积，还原通道数
            nn.GroupNorm(max(1, hidden_dim // 8), hidden_dim),               # 第二层归一化
            nn.Tanh()                                                        # 输出范围 [-1,1]，防止导数过大导致数值不稳定
        )

    def forward(self, t, h):
        # t: 当前积分时刻（标量张量），本实现中动力学与时间无关，故未直接使用 t
        return self.ode_net(h)         # 返回 dh/dt，形状与 h 相同


class SimpleODEBlock(nn.Module):
    """
    将 ODE 函数封装为一个可微"层"：输入 h(0)，输出 h(solve_time)。
    内部按优先级依次尝试 dopri5（自适应步长）→ rk4 → euler，
    确保在数值不稳定时自动降级到更保守的求解器。
    """
    def __init__(self, odefunc, solve_time=0.5):
        super().__init__()
        self.odefunc = odefunc         # 动力学函数 f(t, h)
        self.solve_time = solve_time   # ODE 积分终止时刻（起始时刻固定为 0）

    def forward(self, h):
        # 构造积分时间点 [0, solve_time]，求解器将在这两个时刻之间积分
        t = torch.tensor([0, self.solve_time]).float().to(h.device)

        try:
            # 首选：dopri5（Dormand-Prince 4/5 阶自适应步长），精度最高
            result = odeint(self.odefunc, h, t, method='dopri5',
                            options={'atol': 1e-6, 'rtol': 1e-5})[1]  # [1] 取终止时刻的解
        except:
            try:
                # 备选：rk4（固定步长 4 阶 Runge-Kutta），dopri5 发散时使用
                result = odeint(self.odefunc, h, t, method='rk4',
                                options={'step_size': 0.1})[1]
            except:
                # 兜底：euler（显式欧拉法），最简单但精度最低，步长更小以保证稳定
                result = odeint(self.odefunc, h, t, method='euler',
                                options={'step_size': 0.05})[1]

        return result                  # 返回 h(solve_time)，形状与输入 h 相同


class SpatialAttention(nn.Module):
    """
    空间多头自注意力模块：在 H×W 空间维度上建立长程依赖。
    将空间位置视为序列元素，用 Q/K/V 卷积计算注意力权重后聚合空间信息，
    最后加残差连接 + GroupNorm 稳定训练。
    """
    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads             # 注意力头数，越多捕获越多子空间特征
        self.head_dim = channels // num_heads  # 每个头的特征维度

        assert channels % num_heads == 0, "channels 必须能被 num_heads 整除"

        # Q/K/V 均用 1×1 卷积实现线性投影（保留空间维度）
        self.q_conv  = nn.Conv2d(channels, channels, 1)
        self.k_conv  = nn.Conv2d(channels, channels, 1)
        self.v_conv  = nn.Conv2d(channels, channels, 1)
        self.out_conv = nn.Conv2d(channels, channels, 1)  # 输出投影

        self.norm    = nn.GroupNorm(max(1, channels // 8), channels)  # 残差后归一化
        self.dropout = nn.Dropout(0.1)    # 注意力权重 dropout，防止过拟合

    def forward(self, x):
        B, C, H, W = x.shape

        # 生成 Q/K/V 并展平空间维度以便做矩阵注意力
        q = self.q_conv(x).view(B, self.num_heads, self.head_dim, H * W)   # [B, heads, head_dim, HW]
        k = self.k_conv(x).view(B, self.num_heads, self.head_dim, H * W)
        v = self.v_conv(x).view(B, self.num_heads, self.head_dim, H * W)

        # 缩放点积注意力：attn[i,j] 表示位置 i 关注位置 j 的权重
        attn = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)  # [B, heads, HW, HW]
        attn = F.softmax(attn, dim=-1)    # 按源位置归一化
        attn = self.dropout(attn)

        # 用注意力权重加权聚合 V
        out = torch.matmul(v, attn.transpose(-2, -1))   # [B, heads, head_dim, HW]
        out = out.view(B, C, H, W)        # 还原为空间特征图
        out = self.out_conv(out)          # 输出线性投影

        # 残差连接 + 归一化（Pre-Norm 风格）
        out = out + x
        out = self.norm(out)

        return out


class SAConvLSTMCell(nn.Module):
    """
    空间注意力增强的 ConvLSTM 单元（SA-ConvLSTM）。
    在标准 ConvLSTM 的基础上，在更新隐藏状态 h 后追加空间注意力模块，
    使模型能够聚焦于空间上更重要的区域。
    """
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels

        padding = kernel_size // 2     # same padding，保持空间分辨率不变

        # 一次卷积同时计算输入门(i)、遗忘门(f)、输出门(o)、候选状态(g) 的预激活值
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,  # 拼接输入 x 与上一时刻隐藏状态 h
            hidden_channels * 4,            # 4 个门的输出拼在一起
            kernel_size,
            padding=padding
        )

        self.spatial_attention = SpatialAttention(hidden_channels)  # 作用于更新后的 h

    def forward(self, x, h, c):
        # 拼接当前输入与上一时刻隐藏状态，输入卷积层
        combined = torch.cat([x, h], dim=1)   # [B, in+hidden, H, W]
        conv_out = self.conv(combined)         # [B, hidden*4, H, W]

        # 按通道均分为四份，分别对应四个门
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_out, conv_out.size(1) // 4, dim=1)

        i = torch.sigmoid(cc_i)   # 输入门：决定哪些新信息写入记忆
        f = torch.sigmoid(cc_f)   # 遗忘门：决定哪些旧记忆被遗忘
        o = torch.sigmoid(cc_o)   # 输出门：决定从记忆中读取哪些信息
        g = torch.tanh(cc_g)      # 候选记忆：当前时刻的候选状态

        c_next = f * c + i * g    # 更新记忆单元（cell state）
        h_next = o * torch.tanh(c_next)  # 更新隐藏状态（hidden state）

        # 对更新后的隐藏状态施加空间注意力，聚焦关键区域
        h_next = self.spatial_attention(h_next)

        return h_next, c_next


class NODESAConvLSTMCell(nn.Module):
    """
    Neural ODE + 空间注意力 ConvLSTM 的组合单元。
    SA-ConvLSTM 输出 h_sa 后，可选地用 ODE 对 h_sa 做连续时间演化，
    再以可学习权重 node_weight 做软融合：h = (1-w)*h_sa + w*h_ode。
    node_weight 初始为 0.3，通过训练自动调整 ODE 对最终输出的贡献比例。
    """
    def __init__(self, in_channels, hidden_channels, kernel_size=3, use_node=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_node = use_node       # 是否启用 Neural ODE 分支

        self.sa_convlstm = SAConvLSTMCell(in_channels, hidden_channels, kernel_size)  # 基础 SA-ConvLSTM 单元

        if use_node:
            self.ode_func  = SimpleODEFunc(hidden_channels)               # ODE 动力学函数
            self.ode_block = SimpleODEBlock(self.ode_func, solve_time=0.3)  # ODE 积分块（积分 0→0.3）
            self.node_weight = nn.Parameter(torch.tensor(0.3))            # 可学习的 ODE 融合权重，初始值 0.3

    def forward(self, x, h, c):
        # SA-ConvLSTM 前向传播，得到主隐藏状态
        h_sa, c_next = self.sa_convlstm(x, h, c)

        if self.use_node:
            h_node = self.ode_block(h_sa)                  # 对 h_sa 做连续时间演化
            weight  = torch.sigmoid(self.node_weight)      # Sigmoid 将权重约束到 (0,1)
            h_next  = (1 - weight) * h_sa + weight * h_node  # 软融合：保留 SA 信息的同时引入 ODE 动力学
        else:
            h_next = h_sa                                  # 关闭 ODE 时直接使用 SA-ConvLSTM 输出

        return h_next, c_next


class TemporalAttention(nn.Module):
    """
    时序多头自注意力模块：在时间步维度上建立长程依赖。
    将各时间步的隐藏状态堆叠为序列，用 Transformer 风格的 Q/K/V 注意力
    重新加权各时间步的贡献，使模型可以"回顾"历史时刻中最相关的特征。
    """
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads  = num_heads
        self.head_dim   = hidden_dim // num_heads

        # 使用 Linear 而非 Conv2d，因为注意力在时间维度上操作（需展平空间维）
        self.q_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(0.1)
        self.scale = math.sqrt(self.head_dim)  # 缩放因子，防止点积结果过大导致梯度消失

    def forward(self, hidden_states):
        # hidden_states: List[Tensor]，每个元素形状 [B, C, H, W]，长度为 T
        if len(hidden_states) <= 1:
            return hidden_states       # 只有 1 个时间步时无需注意力，直接返回

        B, C, H, W = hidden_states[0].shape
        T = len(hidden_states)

        # 堆叠时间步：[T, B, C, H, W] -> permute -> [B, H, W, T, C] -> reshape -> [B*H*W, T, C]
        # 目的：将每个空间位置视为独立序列，在 T 维度上做注意力
        stacked  = torch.stack(hidden_states, dim=1)          # [B, T, C, H, W]
        reshaped = stacked.permute(0, 3, 4, 1, 2).contiguous()  # [B, H, W, T, C]
        reshaped = reshaped.view(B * H * W, T, C)             # [B*H*W, T, C]

        # 线性投影生成 Q/K/V
        Q = self.q_proj(reshaped)   # [B*H*W, T, C]
        K = self.k_proj(reshaped)
        V = self.v_proj(reshaped)

        # 拆分多头：[B*H*W, T, heads, head_dim] -> transpose -> [B*H*W, heads, T, head_dim]
        Q = Q.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [B*H*W, heads, T, T]
        attn   = F.softmax(scores, dim=-1)                           # 在时间维度上归一化
        attn   = self.dropout(attn)

        # 加权聚合 V，还原为空间特征图形式
        attended = torch.matmul(attn, V)                             # [B*H*W, heads, T, head_dim]
        attended = attended.transpose(1, 2).contiguous()             # [B*H*W, T, heads, head_dim]
        attended = attended.view(B * H * W, T, self.hidden_dim)      # 合并多头 [B*H*W, T, C]
        attended = self.out_proj(attended)                           # 输出投影 [B*H*W, T, C]

        # 还原空间维度：[B*H*W, T, C] -> [B, H, W, T, C] -> [B, T, C, H, W]
        attended = attended.view(B, H, W, T, C)
        attended = attended.permute(0, 3, 4, 1, 2).contiguous()      # [B, T, C, H, W]

        # 拆回列表格式，与输入保持一致
        attended_states = [attended[:, t] for t in range(T)]         # List[Tensor([B, C, H, W])]
        return attended_states


class SimpleNODESAConvLSTM(nn.Module):
    """
    主干网络：简化版 NODE-SA-ConvLSTM。
    处理流程：
      1. 输入投影：将原始通道数映射到隐藏维度
      2. 逐时间步通过多层 NODESAConvLSTMCell（可选 NODE）
      3. 对最后一层的所有时间步隐藏状态做时序注意力
      4. 取最后时间步的增强隐藏状态经输出层预测
    输入：[B, 8, T, H, W]（8 个气象变量，T=6 个历史时刻）
    输出：[B, 4, H, W]（预测 u10/v10/ssrd/fdir 的下一时刻值）
    """
    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, num_layers=3, num_heads=8, dropout=0.1,
                 use_node=True, node_layers=None):
        super().__init__()

        self.seq_len    = seq_len       # 输入历史时间步数
        self.hidden_dim = hidden_dim    # 各层统一隐藏维度
        self.num_layers = num_layers    # ConvLSTM 堆叠层数
        self.use_node   = use_node      # 全局 NODE 开关

        # node_layers 指定哪些层启用 ODE，默认只在最后一层启用（计算量最小）
        if node_layers is None:
            self.node_layers = [num_layers - 1]   # 默认：仅最后一层使用 NODE
        else:
            self.node_layers = node_layers

        print(f"🔧 简化版NODE-SA-ConvLSTM初始化:")
        print(f"  输入通道: {input_channels}")
        print(f"  隐藏维度: {hidden_dim}")
        print(f"  输出通道: {output_channels}")
        print(f"  序列长度: {seq_len}")
        print(f"  层数: {num_layers}")
        print(f"  NODE使用: {'✅ 启用' if use_node else '❌ 禁用'}")
        if use_node:
            print(f"  NODE层: {self.node_layers}")

        # 输入投影：1×1 卷积将原始通道数映射到统一隐藏维度
        self.input_proj = nn.Conv2d(input_channels, hidden_dim, 1)

        # 逐层构建 NODESAConvLSTMCell，按 node_layers 决定是否启用 ODE
        self.convlstm_layers = nn.ModuleList()
        for i in range(num_layers):
            use_node_layer = use_node and (i in self.node_layers)  # 该层是否启用 ODE
            # 所有层输入维度均为 hidden_dim（前一层输出直接作为下一层输入）
            input_dim = hidden_dim
            self.convlstm_layers.append(
                NODESAConvLSTMCell(input_dim, hidden_dim, use_node=use_node_layer)
            )

        # 时序注意力：作用于最后一层所有时刻的隐藏状态
        self.temporal_attention = TemporalAttention(hidden_dim, num_heads)

        # 输出头：将隐藏状态解码为预测值
        self.output_layer = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),  # 特征压缩
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),                                    # 防止过拟合
            nn.Conv2d(hidden_dim // 2, output_channels, 1)          # 投影到输出变量数
        )

        self.dropout = nn.Dropout(dropout)   # 各层隐藏状态的 dropout

        self._initialize_weights()           # 初始化所有层的权重

    def _initialize_weights(self):
        """对不同类型的层使用对应的最优初始化策略"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 卷积层用 Kaiming 初始化，适配 ReLU 激活
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                # 归一化层：weight=1, bias=0（等价于初始时不做缩放/偏移）
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 全连接层用 Xavier 初始化，适配对称激活（tanh/softmax）
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x 输入形状：[B, C_total, T, H, W]，C_total=8（8 个气象变量）
        B, C_total, T, H, W = x.size()
        assert C_total == 8, f"输入通道数应为8，实际得到{C_total}"
        assert T == self.seq_len, f"序列长度应为{self.seq_len}，实际得到{T}"

        # 调整维度顺序：[B, C, T, H, W] -> [B, T, C, H, W]，便于按时间步索引
        x = x.permute(0, 2, 1, 3, 4)

        # 初始化各层的隐藏状态 (h, c) 为全零
        hiddens = [(torch.zeros(B, self.hidden_dim, H, W).to(x.device),
                    torch.zeros(B, self.hidden_dim, H, W).to(x.device))
                   for _ in range(self.num_layers)]

        # 收集每一层所有时间步的隐藏状态，供时序注意力使用
        all_hidden_states = [[] for _ in range(self.num_layers)]

        # 按时间步展开序列
        for t in range(T):
            xt = x[:, t]                          # 取第 t 个时间步 [B, C, H, W]

            features = self.input_proj(xt)         # 输入投影 [B, hidden_dim, H, W]

            layer_input = features
            for layer_idx in range(self.num_layers):
                h, c = hiddens[layer_idx]          # 取当前层上一时刻的隐藏状态

                h_new, c_new = self.convlstm_layers[layer_idx](layer_input, h, c)  # 单步前向

                h_new = self.dropout(h_new)         # 隐藏状态 dropout

                hiddens[layer_idx] = (h_new, c_new)   # 更新当前层状态
                all_hidden_states[layer_idx].append(h_new)  # 保存本时刻输出
                layer_input = h_new                 # 当前层输出作为下一层输入

        # 对最后一层的所有时刻隐藏状态做时序注意力，重新加权各时刻贡献
        enhanced_states = self.temporal_attention(all_hidden_states[-1])  # List[T] of [B, hidden, H, W]
        final_hidden = enhanced_states[-1]  # 取注意力增强后的最后时刻隐藏状态 [B, hidden, H, W]

        # 解码为预测输出
        output = self.output_layer(final_hidden)   # [B, output_channels, H, W]

        return output


def create_simple_node_sa_convlstm(config=None):
    """
    工厂函数：合并默认配置与用户配置后实例化 SimpleNODESAConvLSTM。
    调用方只需传入需要覆盖的字段，其余使用默认值。
    """
    default_config = {
        'input_channels': 8,    # 输入气象变量数（u10, v10, ssrd, fdir 等）
        'hidden_dim': 64,        # 隐藏状态通道数
        'output_channels': 4,   # 预测变量数
        'seq_len': 6,            # 输入序列长度（历史时间步）
        'num_layers': 3,         # ConvLSTM 堆叠层数
        'num_heads': 8,          # 注意力头数
        'dropout': 0.1,          # dropout 率
        'use_node': True,        # 是否启用 Neural ODE
        'node_layers': [2]       # 在第 3 层（索引 2）启用 ODE
    }

    if config:
        default_config.update(config)  # 用户配置覆盖默认值

    return SimpleNODESAConvLSTM(**default_config)


# =================== 配置 ===================
# 多 GPU 时优先使用 cuda:1（避免与其他任务争抢 cuda:0），否则自动降级
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 使用设备: {DEVICE}")

# 模型超参数（比默认配置增大 hidden_dim 和 dropout 以提升容量和正则化）
MODEL_CONFIG = {
    'input_channels': 8,
    'hidden_dim': 80,           # 比默认 64 更大，提升模型容量
    'output_channels': 4,
    'seq_len': 6,
    'num_layers': 3,
    'num_heads': 8,
    'dropout': 0.15,            # 略高于默认 0.1，加强正则
    'use_node': True,
    'node_layers': [2]          # 仅最后一层启用 ODE，平衡精度与计算量
}

# 训练超参数
TRAIN_CONFIG = {
    'epochs': 50,               # 最大训练轮数
    'batch_size': 8,            # 批次大小（气象场图像较大，显存有限时调小）
    'learning_rate': 2e-4,      # 初始学习率
    'weight_decay': 1e-4,       # AdamW L2 正则化系数
    'patience': 12,             # 早停容忍轮数（验证损失连续 12 轮不改善则停止）
    'grad_clip': 0.5,           # 梯度裁剪阈值，防止梯度爆炸（ODE 训练尤为重要）
    'save_freq': 10,            # 每隔多少 epoch 保存一次定期检查点
    'validation_freq': 2        # 每隔多少 epoch 做一次完整验证
}

DATA_PATH = "./preprocessed_v5_sliding"    # 预处理数据根目录
SAVE_DIR  = "./simple_node_sa_convlstm_results"  # 模型检查点与结果保存目录
os.makedirs(SAVE_DIR, exist_ok=True)       # 目录不存在时自动创建


# =================== 数据集类 ===================
class SimpleDataset(Dataset):
    def __init__(self, X_path, Y_path, scaler_path, mask_path, split='train'):
        print(f"🔥 加载{split}数据...")

        self.X     = np.load(X_path).astype(np.float32)      # 输入序列 [S, T, H, W, C]
        self.Y     = np.load(Y_path).astype(np.float32)      # 预测目标 [S, H, W, C]
        self.masks = np.load(mask_path).astype(np.float32)   # 白昼掩码 [S, H, W]

        # 掩码样本数与 Y 不一致时做对齐处理（多则截断，少则用最后一帧重复填充）
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]         # 截断多余掩码
            else:
                last_mask    = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                # 用最后一帧掩码重复填充，保持季节性白昼特征大致正确
                self.masks = np.concatenate(
                    [self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0
                )

        print(f"✅ {split}数据加载完成:")
        print(f"  X形状: {self.X.shape}, Y形状: {self.Y.shape}, Masks形状: {self.masks.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x    = self.X[idx]       # [T, H, W, C]
        y    = self.Y[idx]       # [H, W, C]
        mask = self.masks[idx]   # [H, W]

        # 将通道维从最后移到前面以匹配 PyTorch Conv 格式
        x_transposed = np.transpose(x, (3, 0, 1, 2))   # [T, H, W, C] -> [C, T, H, W]
        y_transposed = np.transpose(y, (2, 0, 1))        # [H, W, C]    -> [C, H, W]

        return (
            torch.FloatTensor(x_transposed),   # 输入 [C, T, H, W]
            torch.FloatTensor(y_transposed),   # 目标 [C, H, W]
            torch.FloatTensor(mask)            # 掩码 [H, W]
        )


# =================== 评估指标计算 ===================
def calculate_metrics(pred, target, mask, var_names=['u10', 'v10', 'ssrd', 'fdir']):
    """
    逐变量计算 MAE 和 RMSE：
    - 风速变量（u10/v10）：全域计算（白天 + 夜间均有效）
    - 辐射变量（ssrd/fdir）：仅在白天区域（mask > 0）计算，夜间值为无效填充
    最后汇总四个变量的总体均值。
    """
    metrics = {}

    # 统一转换为 numpy 数组（支持 Tensor 或 ndarray 输入）
    if isinstance(pred,   torch.Tensor): pred   = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor): target = target.detach().cpu().numpy()
    if isinstance(mask,   torch.Tensor): mask   = mask.detach().cpu().numpy()

    for i, var_name in enumerate(var_names):
        pred_var   = pred[:, i]     # 取第 i 个变量的预测值 [S, H, W]
        target_var = target[:, i]   # 取第 i 个变量的真实值 [S, H, W]

        if var_name in ['ssrd', 'fdir']:
            # 辐射变量：夜间值为无效填充，仅在白天区域（mask > 0）计算指标
            day_mask = mask > 0     # 布尔掩码 [S, H, W]

            if np.sum(day_mask) > 0:
                pred_day   = pred_var[day_mask]    # 展平为一维数组，仅含白天格点
                target_day = target_var[day_mask]
                mae  = mean_absolute_error(target_day, pred_day)
                rmse = np.sqrt(mean_squared_error(target_day, pred_day))
            else:
                # 极少数情况：所有格点均为夜间（如极地冬季），指标置零
                mae  = 0.0
                rmse = 0.0
        else:
            # 风速变量：全域有效，展平所有格点统一计算
            pred_flat   = pred_var.flatten()
            target_flat = target_var.flatten()
            mae  = mean_absolute_error(target_flat, pred_flat)
            rmse = np.sqrt(mean_squared_error(target_flat, pred_flat))

        metrics[f'{var_name}_mae']  = mae
        metrics[f'{var_name}_rmse'] = rmse

    # 汇总：对四个变量的 MAE/RMSE 分别取均值
    all_mae  = [metrics[f'{var}_mae']  for var in var_names]
    all_rmse = [metrics[f'{var}_rmse'] for var in var_names]
    metrics['total_mae']  = np.mean(all_mae)
    metrics['total_rmse'] = np.mean(all_rmse)

    return metrics


# =================== 简化损失函数 ===================
class SimpleLossFunction(nn.Module):
    """
    当前版本使用全局 MSE 损失作为训练信号。
    rad_indices 参数预留接口，后续可在此基础上叠加辐射专用物理约束损失项。
    """
    def __init__(self, rad_indices=[2, 3]):
        super().__init__()
        self.rad_indices = rad_indices  # 预留：辐射通道索引（ssrd=2, fdir=3）

    def forward(self, pred, target, mask):
        # 当前仅用全局 MSE，mask 参数预留供后续加权损失使用
        total_loss = F.mse_loss(pred, target)
        return total_loss


# =================== 训练函数 ===================
def train_simple_model():
    """训练简化版模型的完整流程：数据加载 -> 模型构建 -> 训练循环 -> 结果保存"""

    print("🚀 开始简化版NODE-SA-ConvLSTM训练")
    print("=" * 60)
    print(f"🔥 模型配置: {MODEL_CONFIG}")
    print(f"🔥 训练配置: {TRAIN_CONFIG}")

    # ── 1. 创建模型 ──
    print("\n🔧 创建简化版模型...")
    model = create_simple_node_sa_convlstm(MODEL_CONFIG)
    model = model.to(DEVICE)          # 将模型参数移至目标设备

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ 模型创建完成! 参数量: {total_params:,}")

    # ── 2. 加载数据集 ──
    print("\n📁 加载数据...")
    train_dataset = SimpleDataset(
        os.path.join(DATA_PATH, "X_train.npy"),
        os.path.join(DATA_PATH, "Y_train.npy"),
        os.path.join(DATA_PATH, "scalers.npz"),    # 当前仅做存在性检查，未使用其参数
        os.path.join(DATA_PATH, "solar_masks.npy"),
        split='train'
    )

    val_dataset = SimpleDataset(
        os.path.join(DATA_PATH, "X_test.npy"),
        os.path.join(DATA_PATH, "Y_test.npy"),
        os.path.join(DATA_PATH, "scalers.npz"),
        os.path.join(DATA_PATH, "solar_masks.npy"),
        split='validation'
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=True,                              # 训练集每 epoch 打乱顺序
        num_workers=NUM_WORKERS,
        pin_memory=True,                           # 锁页内存，加速 CPU->GPU 数据传输
        persistent_workers=(NUM_WORKERS > 0)       # 多进程时保留 worker 进程，避免重复启动开销
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False,                             # 验证集不打乱，保证结果可复现
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0)
    )

    print(f"✅ 数据加载完成! 训练: {len(train_dataset)}, 验证: {len(val_dataset)}")

    # ── 3. 优化器、调度器、损失函数 ──
    optimizer = optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']  # L2 正则化
    )

    # ReduceLROnPlateau：当验证损失连续 patience=5 轮不改善时，将学习率乘以 factor=0.7
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',     # 监控损失（越小越好）
        factor=0.7,     # 衰减系数（新 LR = 旧 LR × 0.7）
        patience=5      # 触发衰减所需的连续不改善轮数
    )

    criterion = SimpleLossFunction()   # 当前为全局 MSE 损失

    # 训练历史记录字典，最终保存为 JSON 和 NPZ 文件
    train_history = {
        'train_loss': [], 'val_loss': [], 'learning_rates': [],
        'train_metrics': [], 'val_metrics': []
    }

    best_val_loss    = float('inf')   # 历史最优验证损失
    patience_counter = 0              # 早停计数器：连续未改善的验证 epoch 数
    start_time       = time.time()    # 记录训练开始时间

    # =================== 训练循环 ===================
    print(f"\n🔥 开始训练 {TRAIN_CONFIG['epochs']} 轮...")

    for epoch in range(TRAIN_CONFIG['epochs']):
        epoch_start_time = time.time()

        # ── 训练阶段 ──
        model.train()                  # 启用 Dropout、BatchNorm 的训练模式
        train_loss_epoch = 0.0         # 本 epoch 累计训练损失
        train_preds, train_targets, train_masks = [], [], []  # 收集全量预测，用于 epoch 级指标

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']} [训练]")

        for batch_idx, (model_input, target, mask) in enumerate(train_pbar):
            # non_blocking=True：数据传输与 GPU 计算异步进行，减少等待时间
            model_input = model_input.to(DEVICE, non_blocking=True)  # [B, C, T, H, W]
            target      = target.to(DEVICE, non_blocking=True)        # [B, 4, H, W]
            mask        = mask.to(DEVICE, non_blocking=True)          # [B, H, W]

            optimizer.zero_grad()      # 清空上一 iter 的梯度

            pred = model(model_input)  # 前向传播 [B, 4, H, W]

            loss = criterion(pred, target, mask)   # 计算损失

            loss.backward()            # 反向传播，计算各参数梯度

            # 梯度裁剪：将所有参数梯度的全局范数限制在 grad_clip 以内
            # ODE 求解器的梯度容易爆炸，此步骤尤为重要
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG['grad_clip'])

            optimizer.step()           # 更新模型参数

            train_loss_epoch += loss.item()   # 累加本 iter 损失

            # 保存到 CPU 以节省 GPU 显存，epoch 结束后统一计算指标
            train_preds.append(pred.detach().cpu())
            train_targets.append(target.detach().cpu())
            train_masks.append(mask.detach().cpu())

            # 实时更新进度条显示当前 iter 的损失和学习率
            train_pbar.set_postfix({
                'Loss': f"{loss.item():.6f}",
                'LR':   f"{optimizer.param_groups[0]['lr']:.2e}"
            })

        # 计算本 epoch 的平均训练损失
        avg_train_loss = train_loss_epoch / len(train_loader)

        # 拼接所有 batch 的预测值，计算 epoch 级评估指标
        train_pred_all   = torch.cat(train_preds,   dim=0)
        train_target_all = torch.cat(train_targets, dim=0)
        train_mask_all   = torch.cat(train_masks,   dim=0)
        train_metrics    = calculate_metrics(train_pred_all, train_target_all, train_mask_all)

        # ── 验证阶段（按 validation_freq 频率执行）──
        if (epoch + 1) % TRAIN_CONFIG['validation_freq'] == 0:
            model.eval()               # 关闭 Dropout/BatchNorm 的训练行为
            val_loss_epoch = 0.0
            val_preds, val_targets, val_masks = [], [], []

            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']} [验证]")

            with torch.no_grad():      # 关闭梯度计算，节省显存和推理时间
                for model_input, target, mask in val_pbar:
                    model_input = model_input.to(DEVICE, non_blocking=True)
                    target      = target.to(DEVICE, non_blocking=True)
                    mask        = mask.to(DEVICE, non_blocking=True)

                    pred = model(model_input)            # 前向推理
                    loss = criterion(pred, target, mask)

                    val_loss_epoch += loss.item()

                    val_preds.append(pred.detach().cpu())
                    val_targets.append(target.detach().cpu())
                    val_masks.append(mask.detach().cpu())

                    val_pbar.set_postfix({'Val Loss': f"{loss.item():.6f}"})

            avg_val_loss = val_loss_epoch / len(val_loader)

            val_pred_all   = torch.cat(val_preds,   dim=0)
            val_target_all = torch.cat(val_targets, dim=0)
            val_mask_all   = torch.cat(val_masks,   dim=0)
            val_metrics    = calculate_metrics(val_pred_all, val_target_all, val_mask_all)

            # ── 早停与最优模型保存 ──
            if avg_val_loss < best_val_loss:
                best_val_loss    = avg_val_loss
                patience_counter = 0              # 改善：重置早停计数器

                # 保存完整检查点（含训练配置，方便恢复训练或直接推理）
                torch.save({
                    'epoch':               epoch + 1,
                    'model_state_dict':    model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_config':        MODEL_CONFIG,
                    'train_config':        TRAIN_CONFIG,
                    'best_val_loss':       best_val_loss,
                    'val_metrics':         val_metrics
                }, os.path.join(SAVE_DIR, 'best_model.pth'))

            else:
                patience_counter += 1             # 未改善：计数器累加

            # 记录历史指标
            train_history['train_loss'].append(avg_train_loss)
            train_history['val_loss'].append(avg_val_loss)
            train_history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            train_history['train_metrics'].append(train_metrics)
            train_history['val_metrics'].append(val_metrics)

            # 根据验证损失调整学习率（ReduceLROnPlateau 在此处触发）
            scheduler.step(avg_val_loss)

            # 打印本 epoch 汇总信息
            epoch_time = time.time() - epoch_start_time
            print(f"\n📊 Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']} 完成 ({epoch_time:.2f}s)")
            print(
                f"  训练损失: {avg_train_loss:.6f} | 验证损失: {avg_val_loss:.6f} "
                f"{'🎯' if avg_val_loss == best_val_loss else ''}"   # 🎯 标记新最优
            )
            print(
                f"  学习率: {optimizer.param_groups[0]['lr']:.2e} | "
                f"早停: {patience_counter}/{TRAIN_CONFIG['patience']}"
            )

            # 逐变量打印训练与验证的 MAE/RMSE
            print(f"\n  📈 训练指标 [MAE | RMSE]:")
            print(f"    u10 (风速U):   {train_metrics['u10_mae']:.6f} | {train_metrics['u10_rmse']:.6f}")
            print(f"    v10 (风速V):   {train_metrics['v10_mae']:.6f} | {train_metrics['v10_rmse']:.6f}")
            print(f"    ssrd(太阳辐射): {train_metrics['ssrd_mae']:.6f} | {train_metrics['ssrd_rmse']:.6f}")
            print(f"    fdir(直射辐射): {train_metrics['fdir_mae']:.6f} | {train_metrics['fdir_rmse']:.6f}")
            print(f"    总体:          {train_metrics['total_mae']:.6f} | {train_metrics['total_rmse']:.6f}")

            print(f"\n  📈 验证指标 [MAE | RMSE]:")
            print(f"    u10 (风速U):   {val_metrics['u10_mae']:.6f} | {val_metrics['u10_rmse']:.6f}")
            print(f"    v10 (风速V):   {val_metrics['v10_mae']:.6f} | {val_metrics['v10_rmse']:.6f}")
            print(f"    ssrd(太阳辐射): {val_metrics['ssrd_mae']:.6f} | {val_metrics['ssrd_rmse']:.6f}")
            print(f"    fdir(直射辐射): {val_metrics['fdir_mae']:.6f} | {val_metrics['fdir_rmse']:.6f}")
            print(f"    总体:          {val_metrics['total_mae']:.6f} | {val_metrics['total_rmse']:.6f}")

        else:
            # 非验证 epoch：只记录训练损失，跳过完整验证以节省时间
            train_history['train_loss'].append(avg_train_loss)
            train_history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            train_history['train_metrics'].append(train_metrics)

            epoch_time = time.time() - epoch_start_time
            print(f"\n📊 Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']} [仅训练] ({epoch_time:.2f}s)")
            print(f"  训练损失: {avg_train_loss:.6f}")
            print(f"  总体MAE: {train_metrics['total_mae']:.6f} | 总体RMSE: {train_metrics['total_rmse']:.6f}")

        # 定期保存检查点（与"最优模型"独立，用于断点续训）
        if (epoch + 1) % TRAIN_CONFIG['save_freq'] == 0:
            torch.save({
                'epoch':               epoch + 1,
                'model_state_dict':    model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'model_config':        MODEL_CONFIG,
                'train_config':        TRAIN_CONFIG
            }, os.path.join(SAVE_DIR, f'checkpoint_epoch_{epoch + 1}.pth'))

        # 早停检查：连续 patience 轮验证损失未改善则终止训练
        if patience_counter >= TRAIN_CONFIG['patience']:
            print(f"\n⏰ 早停触发! 在epoch {epoch + 1}停止训练")
            break

    # =================== 训练完成，保存最终产物 ===================
    total_time = time.time() - start_time
    print(f"\n🎉 训练完成!")
    print(f"  总训练时间: {total_time / 3600:.2f} 小时")
    print(f"  最佳验证损失: {best_val_loss:.6f}")

    # 保存最终模型（含完整训练历史，用于事后分析）
    torch.save({
        'epoch':              epoch + 1,
        'model_state_dict':   model.state_dict(),
        'model_config':       MODEL_CONFIG,
        'train_config':       TRAIN_CONFIG,
        'best_val_loss':      best_val_loss,
        'train_history':      train_history,
        'total_training_time': total_time
    }, os.path.join(SAVE_DIR, 'final_model.pth'))

    # 保存训练历史为 JSON（方便用 Python dict 直接读取，供绘图或汇报使用）
    with open(os.path.join(SAVE_DIR, 'training_history.json'), 'w') as f:
        history_to_save = {}
        for key, value in train_history.items():
            if isinstance(value, list):
                # 将 numpy 浮点数转为 Python float，使其可被 JSON 序列化
                history_to_save[key] = [
                    {k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                     for k, v in item.items()} if isinstance(item, dict) else float(item)
                    for item in value
                ]
            else:
                history_to_save[key] = value
        json.dump(history_to_save, f, indent=2)

    # 保存训练历史为 NPZ（适合 numpy 直接加载，支持后续绘图脚本读取）
    try:
        train_loss_array     = np.array(train_history['train_loss'])
        val_loss_array       = np.array(train_history['val_loss'])
        learning_rates_array = np.array(train_history['learning_rates'])

        train_metrics_dict = {}
        val_metrics_dict   = {}

        # 将 List[dict] 格式的逐 epoch 指标转置为 dict[metric_name -> array]
        if 'train_metrics' in train_history and len(train_history['train_metrics']) > 0:
            for key in train_history['train_metrics'][0].keys():
                train_metrics_dict[f'train_{key}'] = np.array(
                    [m[key] for m in train_history['train_metrics']]
                )

        if 'val_metrics' in train_history and len(train_history['val_metrics']) > 0:
            for key in train_history['val_metrics'][0].keys():
                val_metrics_dict[f'val_{key}'] = np.array(
                    [m[key] for m in train_history['val_metrics']]
                )

        np.savez(
            os.path.join(SAVE_DIR, 'final_history.npz'),
            train_loss=train_loss_array,
            val_loss=val_loss_array,
            learning_rates=learning_rates_array,
            **train_metrics_dict,   # 解包训练指标字典
            **val_metrics_dict      # 解包验证指标字典
        )
        print(f"💾 已保存训练历史到 final_history.npz")

    except Exception as e:
        print(f"❌ 保存NPZ文件失败: {e}")
        import traceback
        traceback.print_exc()   # 打印完整堆栈，方便排查保存失败原因

    print(f"\n💾 所有文件已保存到: {SAVE_DIR}")
    return model, train_history, best_val_loss


# =================== 主执行函数 ===================
if __name__ == "__main__":
    print("🚀 简化版NODE-SA-ConvLSTM训练程序")
    print(f"设备: {DEVICE}")
    print(f"专注于核心功能，输出MAE和RMSE指标")

    try:
        model, history, best_loss = train_simple_model()

        print(f"\n🎯 训练完成!")
        print(f"  最佳验证损失: {best_loss:.6f}")

    except KeyboardInterrupt:
        # 用户按 Ctrl+C 中断时给出友好提示，已保存的检查点不受影响
        print(f"\n⚠️ 训练被用户中断")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()   # 打印完整堆栈，方便定位异常来源

