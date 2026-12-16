# =========================================================
#  Simple NODE-SA-ConvLSTM 预测脚本 (添加反标准化功能)
#  职责：加载训练好的模型，对测试集进行推理，
#        反标准化预测结果并计算物理量纲下的评估指标，
#        最终输出 CSV、JSON、PNG 可视化报告。
# =========================================================
import os                              # 操作系统接口（路径拼接、目录创建等）
import numpy as np                    # 数值计算库
import torch                          # PyTorch 深度学习框架
import torch.nn as nn                 # 神经网络模块（模型定义中使用）
import torch.nn.functional as F       # 无状态函数式接口（softmax 等）
from torch.utils.data import DataLoader, Dataset  # 数据集基类与批次加载器
import matplotlib.pyplot as plt       # 绘图库（条形图、散点图、直方图）
import seaborn as sns                 # 统计可视化库（当前预留，未显式调用）
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # 回归评估指标
from scipy.stats import pearsonr      # Pearson 相关系数计算
import pandas as pd                   # 数据处理库（保存 CSV 指标表）
from datetime import datetime         # 时间戳，用于文件命名
import warnings                       # 警告过滤
from tqdm import tqdm                 # 进度条
import json                           # JSON 序列化，用于保存指标
import math                           # 数学函数（注意力缩放因子 sqrt）
from torchdiffeq import odeint        # Neural ODE 数值求解器

warnings.filterwarnings('ignore')     # 屏蔽无关警告，保持输出简洁

# Matplotlib 中文字体配置（防止中文标题/标签乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']      # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False         # 修复负号显示为方框的问题


# =================== 模型定义（与训练时完全一致）===================
# ⚠️ 推理脚本中的模型结构必须与训练脚本保持逐字节一致，
#    否则 load_state_dict 会因键名不匹配而报错。

class SimpleODEFunc(nn.Module):
    """Neural ODE 动力学函数 f(t,h)，定义隐藏状态的变化率 dh/dt"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.ode_net = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),            # 降维提特征
            nn.GroupNorm(max(1, hidden_dim // 16), hidden_dim // 2),         # 组归一化
            nn.SiLU(inplace=True),                                           # Swish 激活，平滑适合 ODE
            nn.Conv2d(hidden_dim // 2, hidden_dim, 3, padding=1),            # 还原维度
            nn.GroupNorm(max(1, hidden_dim // 8), hidden_dim),
            nn.Tanh()                                                        # 有界输出，防止 ODE 发散
        )

    def forward(self, t, h):
        return self.ode_net(h)   # t 参数由 odeint 传入，本实现的动力学与时间无关


class SimpleODEBlock(nn.Module):
    """将 ODE 函数封装为"层"：输入 h(0)，输出 h(solve_time)。按精度降级求解"""
    def __init__(self, odefunc, solve_time=0.5):
        super().__init__()
        self.odefunc = odefunc
        self.solve_time = solve_time   # ODE 积分终止时刻

    def forward(self, h):
        t = torch.tensor([0, self.solve_time]).float().to(h.device)   # 积分区间 [0, solve_time]

        try:
            # 首选：dopri5（自适应步长，高精度）
            result = odeint(self.odefunc, h, t, method='dopri5',
                            options={'atol': 1e-6, 'rtol': 1e-5})[1]
        except:
            try:
                # 备选：rk4（固定步长，4 阶精度）
                result = odeint(self.odefunc, h, t, method='rk4',
                                options={'step_size': 0.1})[1]
            except:
                # 兜底：euler（最简单，步长最小以保稳定）
                result = odeint(self.odefunc, h, t, method='euler',
                                options={'step_size': 0.05})[1]

        return result   # h(solve_time)，形状与输入 h 相同


class SpatialAttention(nn.Module):
    """空间多头自注意力：在 H×W 空间维度上建立长程依赖"""
    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = channels // num_heads

        assert channels % num_heads == 0   # 通道数必须能被头数整除

        # Q/K/V 投影均用 1×1 卷积实现（保留空间维度）
        self.q_conv   = nn.Conv2d(channels, channels, 1)
        self.k_conv   = nn.Conv2d(channels, channels, 1)
        self.v_conv   = nn.Conv2d(channels, channels, 1)
        self.out_conv = nn.Conv2d(channels, channels, 1)   # 输出投影

        self.norm    = nn.GroupNorm(max(1, channels // 8), channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        B, C, H, W = x.shape

        # 生成 Q/K/V 并展平空间维度
        q = self.q_conv(x).view(B, self.num_heads, self.head_dim, H * W)
        k = self.k_conv(x).view(B, self.num_heads, self.head_dim, H * W)
        v = self.v_conv(x).view(B, self.num_heads, self.head_dim, H * W)

        # 缩放点积注意力
        attn = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 加权聚合后还原空间维度
        out = torch.matmul(v, attn.transpose(-2, -1))
        out = out.view(B, C, H, W)
        out = self.out_conv(out)

        out = out + x      # 残差连接
        out = self.norm(out)

        return out


class SAConvLSTMCell(nn.Module):
    """带空间注意力的 ConvLSTM 单元：标准 LSTM 门控 + 对 h 的空间注意力"""
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels

        padding = kernel_size // 2   # same padding，保持空间分辨率

        # 一次卷积同时计算 i/f/o/g 四个门的预激活值
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,   # 拼接 x 与 h
            hidden_channels * 4,             # 4 个门
            kernel_size,
            padding=padding
        )

        self.spatial_attention = SpatialAttention(hidden_channels)   # 对更新后的 h 施加注意力

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)   # 拼接输入与上一时刻隐藏状态
        conv_out = self.conv(combined)

        # 按通道均分为四门
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_out, conv_out.size(1) // 4, dim=1)

        i = torch.sigmoid(cc_i)    # 输入门
        f = torch.sigmoid(cc_f)    # 遗忘门
        o = torch.sigmoid(cc_o)    # 输出门
        g = torch.tanh(cc_g)       # 候选记忆

        c_next = f * c + i * g              # 更新记忆单元
        h_next = o * torch.tanh(c_next)     # 更新隐藏状态

        h_next = self.spatial_attention(h_next)   # 空间注意力增强

        return h_next, c_next


class NODESAConvLSTMCell(nn.Module):
    """SA-ConvLSTM 单元 + 可选 Neural ODE 分支，软融合两路输出"""
    def __init__(self, in_channels, hidden_channels, kernel_size=3, use_node=True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.use_node = use_node

        self.sa_convlstm = SAConvLSTMCell(in_channels, hidden_channels, kernel_size)

        if use_node:
            self.ode_func    = SimpleODEFunc(hidden_channels)
            self.ode_block   = SimpleODEBlock(self.ode_func, solve_time=0.3)
            self.node_weight = nn.Parameter(torch.tensor(0.3))   # 可学习融合权重，初始 0.3

    def forward(self, x, h, c):
        h_sa, c_next = self.sa_convlstm(x, h, c)   # SA-ConvLSTM 主路输出

        if self.use_node:
            h_node  = self.ode_block(h_sa)              # ODE 连续演化输出
            weight  = torch.sigmoid(self.node_weight)   # 权重约束到 (0,1)
            h_next  = (1 - weight) * h_sa + weight * h_node   # 加权融合
        else:
            h_next = h_sa

        return h_next, c_next


class TemporalAttention(nn.Module):
    """时序多头自注意力：在时间步维度上建立长程依赖，重新加权各时刻贡献"""
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads  = num_heads
        self.head_dim   = hidden_dim // num_heads

        # Linear 投影（Q/K/V），在时间维度上操作
        self.q_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj  = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(0.1)
        self.scale   = math.sqrt(self.head_dim)   # 缩放因子

    def forward(self, hidden_states):
        if len(hidden_states) <= 1:
            return hidden_states   # 单时间步无需注意力

        B, C, H, W = hidden_states[0].shape
        T = len(hidden_states)

        # 堆叠时间步并展平空间维度：[B*H*W, T, C]，对每个空间位置独立做时序注意力
        stacked  = torch.stack(hidden_states, dim=1)
        reshaped = stacked.permute(0, 3, 4, 1, 2).contiguous()
        reshaped = reshaped.view(B * H * W, T, C)

        Q = self.q_proj(reshaped)
        K = self.k_proj(reshaped)
        V = self.v_proj(reshaped)

        # 拆分多头
        Q = Q.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn   = F.softmax(scores, dim=-1)
        attn   = self.dropout(attn)

        # 加权聚合并还原空间维度
        attended = torch.matmul(attn, V)
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(B * H * W, T, self.hidden_dim)
        attended = self.out_proj(attended)

        attended = attended.view(B, H, W, T, C)
        attended = attended.permute(0, 3, 4, 1, 2).contiguous()

        attended_states = [attended[:, t] for t in range(T)]   # 拆回列表格式
        return attended_states


class SimpleNODESAConvLSTM(nn.Module):
    """
    主干网络（推理版）：结构与训练版完全一致，用于加载权重并执行推理。
    输入：[B, 8, T, H, W]  输出：[B, 4, H, W]
    """
    def __init__(self, input_channels=8, hidden_dim=64, output_channels=4,
                 seq_len=6, num_layers=3, num_heads=8, dropout=0.1,
                 use_node=True, node_layers=None):
        super().__init__()

        self.seq_len    = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_node   = use_node

        if node_layers is None:
            self.node_layers = [num_layers - 1]   # 默认仅最后一层启用 ODE
        else:
            self.node_layers = node_layers

        self.input_proj = nn.Conv2d(input_channels, hidden_dim, 1)   # 输入投影

        self.convlstm_layers = nn.ModuleList()
        for i in range(num_layers):
            use_node_layer = use_node and (i in self.node_layers)
            input_dim = hidden_dim   # 各层统一使用 hidden_dim 作为输入维度
            self.convlstm_layers.append(
                NODESAConvLSTMCell(input_dim, hidden_dim, use_node=use_node_layer)
            )

        self.temporal_attention = TemporalAttention(hidden_dim, num_heads)

        self.output_layer = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim // 2, output_channels, 1)   # 最终投影到预测变量数
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C_total, T, H, W = x.size()
        assert C_total == 8, f"输入通道数应为8，实际得到{C_total}"
        assert T == self.seq_len, f"序列长度应为{self.seq_len}，实际得到{T}"

        x = x.permute(0, 2, 1, 3, 4)   # [B, C, T, H, W] -> [B, T, C, H, W]

        # 初始化各层隐藏状态为全零
        hiddens = [(torch.zeros(B, self.hidden_dim, H, W).to(x.device),
                    torch.zeros(B, self.hidden_dim, H, W).to(x.device))
                   for _ in range(self.num_layers)]

        all_hidden_states = [[] for _ in range(self.num_layers)]   # 保存所有时刻隐藏状态

        for t in range(T):
            xt       = x[:, t]                        # 当前时刻输入 [B, C, H, W]
            features = self.input_proj(xt)             # 输入投影 [B, hidden_dim, H, W]

            layer_input = features
            for layer_idx in range(self.num_layers):
                h, c         = hiddens[layer_idx]
                h_new, c_new = self.convlstm_layers[layer_idx](layer_input, h, c)
                h_new        = self.dropout(h_new)
                hiddens[layer_idx] = (h_new, c_new)
                all_hidden_states[layer_idx].append(h_new)
                layer_input = h_new   # 当前层输出作为下一层输入

        # 对最后一层的所有时刻隐藏状态做时序注意力，取增强后的最后时刻
        enhanced_states = self.temporal_attention(all_hidden_states[-1])
        final_hidden    = enhanced_states[-1]

        output = self.output_layer(final_hidden)   # [B, output_channels, H, W]
        return output


# =================== 配置 ===================
# 多 GPU 时优先使用 cuda:1（避免与其他任务争抢 cuda:0）
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 使用设备: {DEVICE}")

# 路径配置
DATA_PATH   = "./preprocessed_v5_sliding"                            # 预处理数据目录
MODEL_PATH  = "./simple_node_sa_convlstm_results/best_model.pth"    # 最优模型检查点路径
RESULTS_DIR = "./prediction_results"                                 # 预测结果输出目录
os.makedirs(RESULTS_DIR, exist_ok=True)

# 变量元信息（与预处理脚本中的通道顺序严格对应）
VAR_NAMES        = ['u10', 'v10', 'ssrd', 'fdir']
VAR_UNITS        = ['m/s', 'm/s', 'J/m²', 'J/m²']
VAR_DESCRIPTIONS = ['10米风速U分量', '10米风速V分量', '太阳辐射', '直射辐射']
RAD_INDICES      = [2, 3]   # 辐射通道的列表索引（ssrd=2, fdir=3）


# =================== 数据集类（含反标准化功能）===================
class PredictionDataset(Dataset):
    """
    测试集数据集类：
    在加载数据的同时读取归一化参数（scalers.npz），
    并提供 denormalize_all_channels 方法将模型输出还原为物理量纲。
    """
    def __init__(self, X_path, Y_path, scaler_path, mask_path, split='test'):
        print(f"🔥 加载{split}数据...")

        self.X     = np.load(X_path).astype(np.float32)      # 输入序列 [N, window, H, W, C]
        self.Y     = np.load(Y_path).astype(np.float32)      # 预测目标 [N, H, W, C]
        self.masks = np.load(mask_path).astype(np.float32)   # 白昼掩码 [N, H, W]

        # 掩码样本数与 Y 不一致时做对齐（多则截断，少则用最后帧填充）
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]   # 截断多余部分
            else:
                last_mask    = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                self.masks   = np.concatenate([self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0)

        # 加载归一化参数（由预处理脚本保存的 scalers.npz）
        scaler_params    = np.load(scaler_path, allow_pickle=True)
        self.main_params = scaler_params['main_params'].item()   # .item() 将 0-d array 转为 dict
        self.aux_params  = scaler_params['aux_params'].item()

        # 从参数字典中提取各统计量，用于后续反标准化
        self.day_means       = self.main_params['day_means']       # 辐射白天均值    [4]
        self.day_stds        = self.main_params['day_stds']        # 辐射白天标准差  [4]
        self.non_rad_means   = self.main_params['non_rad_means']   # 非辐射全局均值  [4]
        self.non_rad_stds    = self.main_params['non_rad_stds']    # 非辐射全局标准差[4]
        self.rad_indices     = self.main_params['rad_indices']     # 辐射通道索引 [2,3]
        self.non_rad_indices = self.main_params['non_rad_indices'] # 非辐射通道索引 [0,1]

        # 打印归一化参数摘要，方便核查与预处理阶段是否一致
        print(f"📊 标准化参数信息:")
        print(f"  辐射通道索引: {self.rad_indices}")
        print(f"  非辐射通道索引: {self.non_rad_indices}")
        for i, var_name in enumerate(VAR_NAMES):
            if i in self.rad_indices:
                print(f"  {var_name} (辐射): day_mean={self.day_means[i]:.6f}, day_std={self.day_stds[i]:.6f}")
            else:
                print(f"  {var_name} (非辐射): mean={self.non_rad_means[i]:.6f}, std={self.non_rad_stds[i]:.6f}")

        print(f"✅ {split}数据加载完成:")
        print(f"  X形状: {self.X.shape}, Y形状: {self.Y.shape}, Masks形状: {self.masks.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x    = self.X[idx]       # [window, H, W, C_x]
        y    = self.Y[idx]       # [H, W, C_y]
        mask = self.masks[idx]   # [H, W]

        # 调整维度顺序以匹配模型期望格式
        x_transposed = np.transpose(x, (3, 0, 1, 2))   # [C, window, H, W]
        y_transposed = np.transpose(y, (2, 0, 1))        # [C, H, W]

        return (
            torch.FloatTensor(x_transposed),
            torch.FloatTensor(y_transposed),
            torch.FloatTensor(mask),
            idx    # 返回样本索引，供后续追踪预测结果与原始时间戳的对应关系
        )

    def denormalize_all_channels(self, data):
        """
        将模型输出（归一化空间）还原到物理量纲：
        - 辐射通道（rad_indices）：使用白天统计量 day_means/day_stds 反 Z-score
        - 非辐射通道（non_rad_indices）：使用全局统计量 non_rad_means/stds 反 Z-score

        参数:
            data : [N, C, H, W]，归一化后的预测值或真实值（numpy 或 Tensor）
        返回:
            denormalized : 与 data 同形状，物理量纲数据
        """
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()

        denormalized = data.copy()   # 深拷贝，不修改原始数据

        for i in range(min(data.shape[1], len(VAR_NAMES))):
            if i in self.rad_indices:
                # 辐射通道：用白天统计量反归一化（与 ImprovedRadiationScaler.transform 对应）
                mean = self.day_means[i]
                std  = self.day_stds[i]
                if std > 0:   # 防止除以 0（std=0 说明 fit 时没有有效白天数据）
                    denormalized[:, i] = data[:, i] * std + mean
                    print(f"    反标准化通道{i}({VAR_NAMES[i]}): mean={mean:.6f}, std={std:.6f}")
            elif i in self.non_rad_indices:
                # 非辐射通道：用全局统计量反归一化
                mean = self.non_rad_means[i]
                std  = self.non_rad_stds[i]
                if std > 0:
                    denormalized[:, i] = data[:, i] * std + mean
                    print(f"    反标准化通道{i}({VAR_NAMES[i]}): mean={mean:.6f}, std={std:.6f}")

        return denormalized


# =================== 评估指标计算（含反标准化）===================
def calculate_comprehensive_metrics_with_denorm(predictions, targets, masks, dataset, rad_indices=RAD_INDICES):
    """
    计算全面评估指标（MAE/RMSE/R²/Pearson/Bias/MAPE），在物理量纲下进行：
    - 辐射变量（ssrd/fdir）：仅对白天格点（mask>0）计算
    - 风速变量（u10/v10）：对所有格点计算

    返回:
        metrics_results  : List[dict]，每个变量的指标字典列表
        predictions_denorm : 反标准化后的预测值
        targets_denorm     : 反标准化后的真实值
    """
    # 统一转换为 numpy 数组（支持 Tensor 输入）
    if torch.is_tensor(predictions): predictions = predictions.cpu().numpy()
    if torch.is_tensor(targets):     targets     = targets.cpu().numpy()
    if torch.is_tensor(masks):       masks       = masks.cpu().numpy()

    print(f"📊 计算评估指标（含反标准化）...")
    print(f"  预测数据形状: {predictions.shape}")
    print(f"  真实数据形状: {targets.shape}")
    print(f"  掩码数据形状: {masks.shape}")

    # 打印反标准化前的值域，用于验证模型输出是否在合理归一化范围内
    print(f"🔄 开始反标准化...")
    print(f"  反标准化前预测值范围:")
    for i, var_name in enumerate(VAR_NAMES):
        if i < predictions.shape[1]:
            print(f"    {var_name}: [{predictions[:, i].min():.6f}, {predictions[:, i].max():.6f}]")

    predictions_denorm = dataset.denormalize_all_channels(predictions)   # 预测值反标准化
    targets_denorm     = dataset.denormalize_all_channels(targets)       # 真实值反标准化

    print(f"✅ 反标准化完成")
    print(f"  反标准化后预测值范围:")
    for i, var_name in enumerate(VAR_NAMES):
        if i < predictions_denorm.shape[1]:
            print(f"    {var_name}: [{predictions_denorm[:, i].min():.6f}, {predictions_denorm[:, i].max():.6f}]")

    metrics_results = []

    for channel_idx in range(min(predictions_denorm.shape[1], targets_denorm.shape[1])):
        channel_name = VAR_NAMES[channel_idx] if channel_idx < len(VAR_NAMES) else f'channel_{channel_idx}'

        # 取当前变量的反标准化预测值与真实值，展平为一维便于计算指标
        pred_channel   = predictions_denorm[:, channel_idx].flatten()
        target_channel = targets_denorm[:, channel_idx].flatten()

        if channel_idx in rad_indices:
            # ── 辐射变量：仅在白天区域（mask>0）计算指标 ──
            masks_flat = masks.flatten()
            day_mask   = masks_flat > 0

            if np.sum(day_mask) > 0:
                pred_day   = pred_channel[day_mask]
                target_day = target_channel[day_mask]

                # 过滤 NaN 和 Inf（ODE 数值不稳定时可能产生）
                valid_mask = ~(np.isnan(pred_day) | np.isnan(target_day) |
                               np.isinf(pred_day) | np.isinf(target_day))

                if np.sum(valid_mask) > 0:
                    pred_valid   = pred_day[valid_mask]
                    target_valid = target_day[valid_mask]

                    mae         = mean_absolute_error(target_valid, pred_valid)
                    rmse        = np.sqrt(mean_squared_error(target_valid, pred_valid))
                    r2          = r2_score(target_valid, pred_valid)
                    correlation, _ = pearsonr(target_valid, pred_valid)
                    bias        = np.mean(pred_valid - target_valid)   # 系统性偏差（正值=高估）
                    mape        = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100  # 防除零

                    n_samples = len(pred_valid)
                    data_type = "daytime_only"
                    print(f"  {channel_name} (白天,反标准化): {n_samples:,} 样本, MAE={mae:.6f}, RMSE={rmse:.6f}")
                else:
                    mae = rmse = r2 = correlation = bias = mape = 0.0
                    n_samples = 0
                    data_type = "no_valid_data"
                    print(f"  {channel_name}: 无有效白天数据")
            else:
                mae = rmse = r2 = correlation = bias = mape = 0.0
                n_samples = 0
                data_type = "no_daytime_data"
                print(f"  {channel_name}: 无白天数据")

        else:
            # ── 风速变量：全域计算指标 ──
            valid_mask = ~(np.isnan(pred_channel) | np.isnan(target_channel) |
                           np.isinf(pred_channel) | np.isinf(target_channel))

            if np.sum(valid_mask) > 0:
                pred_valid   = pred_channel[valid_mask]
                target_valid = target_channel[valid_mask]

                mae         = mean_absolute_error(target_valid, pred_valid)
                rmse        = np.sqrt(mean_squared_error(target_valid, pred_valid))
                r2          = r2_score(target_valid, pred_valid)
                correlation, _ = pearsonr(target_valid, pred_valid)
                bias        = np.mean(pred_valid - target_valid)
                mape        = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100

                n_samples = len(pred_valid)
                data_type = "all_data"
                print(f"  {channel_name} (全部,反标准化): {n_samples:,} 样本, MAE={mae:.6f}, RMSE={rmse:.6f}")
            else:
                mae = rmse = r2 = correlation = bias = mape = 0.0
                n_samples = 0
                data_type = "no_valid_data"
                print(f"  {channel_name}: 无有效数据")

        # 将当前变量的指标存入结果列表
        metrics_results.append({
            'Variable':      channel_name.upper(),
            'Channel_Index': channel_idx,
            'Data_Type':     data_type,
            'N_Samples':     n_samples,
            'MAE':           mae,
            'RMSE':          rmse,
            'R2_Score':      r2,
            'Correlation':   correlation,
            'Bias':          bias,           # 系统性偏差
            'MAPE_Percent':  mape,
            'Units':         VAR_UNITS[channel_idx] if channel_idx < len(VAR_UNITS) else 'unknown',
            'Denormalized':  'Yes'           # 标记所有指标均基于反标准化后的物理值
        })

    return metrics_results, predictions_denorm, targets_denorm


def calculate_detailed_metrics(pred, target, mask, var_names=VAR_NAMES):
    """
    兼容性保留函数（归一化空间的指标计算）。
    新代码请使用 calculate_comprehensive_metrics_with_denorm，
    此函数仅在需要对比归一化前后误差时使用。
    """
    metrics = {}

    if isinstance(pred,   torch.Tensor): pred   = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor): target = target.detach().cpu().numpy()
    if isinstance(mask,   torch.Tensor): mask   = mask.detach().cpu().numpy()

    for i, var_name in enumerate(var_names):
        pred_var   = pred[:, i]
        target_var = target[:, i]

        if var_name in ['ssrd', 'fdir']:   # 辐射通道：仅白天
            day_mask = mask > 0
            if np.sum(day_mask) > 0:
                pred_day   = pred_var[day_mask]
                target_day = target_var[day_mask]
                mae  = mean_absolute_error(target_day, pred_day)
                rmse = np.sqrt(mean_squared_error(target_day, pred_day))
                r2   = r2_score(target_day, pred_day)
                mape = np.mean(np.abs((target_day - pred_day) / (target_day + 1e-8))) * 100
                mean_target = np.mean(target_day)
            else:
                mae = rmse = r2 = mape = mean_target = 0.0
        else:   # 风速通道：全域
            pred_flat   = pred_var.flatten()
            target_flat = target_var.flatten()
            mae  = mean_absolute_error(target_flat, pred_flat)
            rmse = np.sqrt(mean_squared_error(target_flat, pred_flat))
            r2   = r2_score(target_flat, pred_flat)
            mape = np.mean(np.abs((target_flat - pred_flat) / (target_flat + 1e-8))) * 100
            mean_target = np.mean(target_flat)

        metrics[f'{var_name}_mae']         = mae
        metrics[f'{var_name}_rmse']        = rmse
        metrics[f'{var_name}_r2']          = r2
        metrics[f'{var_name}_mape']        = mape
        metrics[f'{var_name}_mean_target'] = mean_target

    # 汇总四个变量的总体均值
    metrics['total_mae']  = np.mean([metrics[f'{v}_mae']  for v in var_names])
    metrics['total_rmse'] = np.mean([metrics[f'{v}_rmse'] for v in var_names])
    metrics['total_r2']   = np.mean([metrics[f'{v}_r2']   for v in var_names])

    return metrics


# =================== 模型预测主函数（含反标准化）===================
def predict_model():
    """
    完整推理流程：
    1. 加载模型检查点
    2. 加载测试数据集（含 scaler 参数）
    3. 批次推理，收集预测值
    4. 反标准化并计算物理量纲指标
    5. 保存 CSV/JSON/NPY 结果文件
    6. 生成可视化图表
    """
    print("🚀 开始模型预测和评估（含反标准化）")
    print("=" * 60)

    # ── 1. 加载模型 ──
    print("📁 加载训练好的模型...")
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件不存在: {MODEL_PATH}")
        return

    # weights_only=False：允许反序列化完整的检查点（含 dict 等非张量对象）
    checkpoint   = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model_config = checkpoint['model_config']   # 读取训练时的模型超参数

    # 按相同配置重建模型结构，再加载权重
    model = SimpleNODESAConvLSTM(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(DEVICE)
    model.eval()   # 关闭 Dropout/BatchNorm 的训练行为

    print(f"✅ 模型加载完成!")
    print(f"  模型配置: {model_config}")
    print(f"  最佳验证损失: {checkpoint['best_val_loss']:.6f}")

    # ── 2. 加载测试数据 ──
    print("\n📁 加载测试数据...")
    test_dataset = PredictionDataset(
        os.path.join(DATA_PATH, "X_test.npy"),
        os.path.join(DATA_PATH, "Y_test.npy"),
        os.path.join(DATA_PATH, "scalers.npz"),   # 归一化参数，供反标准化使用
        os.path.join(DATA_PATH, "solar_masks.npy"),
        split='test'
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,     # 推理不打乱顺序，保证结果与索引严格对应
        num_workers=4,
        pin_memory=True    # 锁页内存加速 CPU->GPU 传输
    )

    print(f"✅ 测试数据加载完成! 样本数: {len(test_dataset)}")

    # ── 3. 批次推理 ──
    print("\n🔮 开始预测...")
    all_preds, all_targets, all_masks, all_indices = [], [], [], []

    with torch.no_grad():   # 推理阶段关闭梯度计算，节省显存
        for model_input, target, mask, indices in tqdm(test_loader, desc="预测中"):
            model_input = model_input.to(DEVICE, non_blocking=True)
            target      = target.to(DEVICE, non_blocking=True)
            mask        = mask.to(DEVICE, non_blocking=True)

            pred = model(model_input)   # 前向推理 [B, 4, H, W]

            # 移至 CPU 保存，避免 GPU 显存持续累积
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
            all_masks.append(mask.cpu())
            all_indices.extend(indices.numpy())   # 记录样本原始索引

    # 拼接所有批次结果
    predictions = torch.cat(all_preds,   dim=0).numpy()   # [N, 4, H, W]
    targets     = torch.cat(all_targets, dim=0).numpy()   # [N, 4, H, W]
    masks       = torch.cat(all_masks,   dim=0).numpy()   # [N, H, W]

    print(f"✅ 预测完成!")
    print(f"  预测结果形状: {predictions.shape}")
    print(f"  目标结果形状: {targets.shape}")

    # ── 4. 计算物理量纲指标（含反标准化）──
    print("\n📊 计算评估指标（含反标准化）...")
    metrics_results, predictions_denorm, targets_denorm = calculate_comprehensive_metrics_with_denorm(
        predictions, targets, masks, test_dataset, RAD_INDICES
    )

    # ── 5. 整理指标 DataFrame 并保存 CSV ──
    df_metrics = pd.DataFrame(metrics_results)

    # 追加模型元信息列，方便多模型对比时区分
    df_metrics['Model']            = 'Simple-NODE-SA-ConvLSTM'
    df_metrics['Model_Config']     = f"hidden_{model_config['hidden_dim']}_layers_{model_config['num_layers']}"
    df_metrics['Training_Epochs']  = 'Unknown'   # 可从训练历史文件中读取
    df_metrics['Best_Val_Loss']    = checkpoint['best_val_loss']
    df_metrics['Inference_Time_Sec'] = 'Unknown' # 可在推理阶段添加计时逻辑
    df_metrics['Total_Samples']    = len(test_dataset)
    df_metrics['Timestamp']        = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 追加 NODE-SA-ConvLSTM 特有超参数列
    df_metrics['Hidden_Dim']  = model_config['hidden_dim']
    df_metrics['Num_Layers']  = model_config['num_layers']
    df_metrics['Num_Heads']   = model_config['num_heads']
    df_metrics['Use_NODE']    = model_config['use_node']
    df_metrics['NODE_Layers'] = str(model_config.get('node_layers', 'default'))

    # 按预设列顺序整理，保证 CSV 可读性
    column_order = [
        'Model', 'Variable', 'Channel_Index', 'Data_Type', 'N_Samples', 'Denormalized',
        'MAE', 'RMSE', 'R2_Score', 'Correlation', 'Bias', 'MAPE_Percent', 'Units',
        'Model_Config', 'Hidden_Dim', 'Num_Layers', 'Num_Heads', 'Use_NODE', 'NODE_Layers',
        'Training_Epochs', 'Best_Val_Loss', 'Inference_Time_Sec', 'Total_Samples', 'Timestamp'
    ]
    df_metrics = df_metrics[column_order]

    # 文件名带时间戳，防止多次运行覆盖
    csv_filename = f"simple_node_sa_convlstm_prediction_metrics_denorm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_metrics.to_csv(csv_filename, index=False, float_format='%.8f')   # 保留 8 位小数
    print(f"\n📄 评估指标已保存: {csv_filename}")

    # 打印格式化性能报告
    print(f"\n🎯 **最终预测性能评估报告 (含反标准化)**")
    print("=" * 60)
    print(f"🏆 Simple-NODE-SA-ConvLSTM预测性能总结 (含反标准化):")
    print("=" * 60)

    for _, row in df_metrics.iterrows():
        var_name    = row['Variable']
        data_type   = row['Data_Type']
        mae         = row['MAE']
        rmse        = row['RMSE']
        r2          = row['R2_Score']
        n_samples   = row['N_Samples']
        units       = row['Units']
        denormalized = row['Denormalized']

        if data_type not in ("no_valid_data", "no_daytime_data"):
            denorm_info = " (反标准化)" if denormalized == 'Yes' else ""
            print(f"{var_name:>6s} ({data_type:>12s}){denorm_info}: "
                  f"MAE={mae:>8.6f} {units}, "
                  f"RMSE={rmse:>8.6f} {units}, "
                  f"R²={r2:>7.5f}, "
                  f"N={n_samples:>8,}")
        else:
            print(f"{var_name:>6s}: {data_type}")

    print("=" * 60)
    print(f"📊 详细指标请查看: {csv_filename}")

    # 打印模型特性与反标准化策略摘要
    print(f"\n🎯 Simple-NODE-SA-ConvLSTM特性总结:")
    print(f"  Neural ODE层: {'启用' if model_config['use_node'] else '禁用'}")
    print(f"  空间注意力机制: 启用")
    print(f"  时间注意力机制: 启用")
    print(f"  隐藏层维度: {model_config['hidden_dim']}")
    print(f"  ConvLSTM层数: {model_config['num_layers']}")
    print(f"  注意力头数: {model_config['num_heads']}")
    print(f"  NODE层位置: {model_config.get('node_layers', 'default')}")

    print(f"\n🔄 反标准化信息:")
    print(f"  风速通道反标准化: 使用 non_rad_means/stds")
    print(f"  辐射通道反标准化: 使用 day_means/stds")
    print(f"  误差计算: 基于反标准化后的真实物理值")

    # ── 6. 保存预测结果（原始归一化 + 反标准化两份）──
    print(f"\n💾 保存预测结果...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 同时保存归一化版（便于复现训练过程中的指标）和反标准化版（便于物理解释）
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_predictions_raw_{timestamp}.npy'),    predictions)
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_targets_raw_{timestamp}.npy'),        targets)
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_predictions_denorm_{timestamp}.npy'), predictions_denorm)
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_targets_denorm_{timestamp}.npy'),     targets_denorm)
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_masks_{timestamp}.npy'),              masks)
    np.save(os.path.join(RESULTS_DIR, f'node_sa_convlstm_indices_{timestamp}.npy'),            np.array(all_indices))

    # 保存 JSON 格式指标（便于其他脚本直接读取，无需解析 CSV）
    with open(os.path.join(RESULTS_DIR, f'node_sa_convlstm_metrics_denorm_{timestamp}.json'), 'w') as f:
        # numpy 浮点数不能直接 JSON 序列化，需转为 Python float
        metrics_to_save = {row['Variable']: {
            'MAE':          float(row['MAE']),
            'RMSE':         float(row['RMSE']),
            'R2_Score':     float(row['R2_Score']),
            'Correlation':  float(row['Correlation']),
            'Bias':         float(row['Bias']),
            'MAPE_Percent': float(row['MAPE_Percent']),
            'Units':        row['Units'],
            'Denormalized': row['Denormalized']
        } for _, row in df_metrics.iterrows()}
        json.dump(metrics_to_save, f, indent=2)

    # ── 7. 可视化 ──
    print(f"\n🎨 生成可视化图表...")
    create_prediction_visualizations_denorm(predictions_denorm, targets_denorm, masks, df_metrics)

    print(f"\n🎉 预测和评估完成!")
    print(f"💾 所有结果已保存到: {RESULTS_DIR}")

    return predictions, targets, masks, df_metrics, predictions_denorm, targets_denorm


# =================== 可视化函数（基于反标准化数据）===================
def create_prediction_visualizations_denorm(predictions_denorm, targets_denorm, masks, df_metrics):
    """
    生成三类可视化图表（均基于物理量纲的反标准化数据）：
    1. 四指标（MAE/RMSE/R²/MAPE）条形对比图
    2. 预测值 vs 真实值散点图（辐射通道只画白天点）
    3. 预测误差分布直方图
    所有图表保存至 RESULTS_DIR，文件名带 "_denorm" 后缀与归一化版区分。
    """
    # 将 DataFrame 转为 dict 便于按变量名快速索引
    metrics_dict = {}
    for _, row in df_metrics.iterrows():
        var_name = row['Variable'].lower()
        metrics_dict[f'{var_name}_mae']  = row['MAE']
        metrics_dict[f'{var_name}_rmse'] = row['RMSE']
        metrics_dict[f'{var_name}_r2']   = row['R2_Score']
        metrics_dict[f'{var_name}_mape'] = row['MAPE_Percent']

    # ── 图 1：四指标条形对比图 ──
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']   # 四个变量对应不同颜色

    # MAE
    mae_values = [metrics_dict[f'{v}_mae'] for v in VAR_NAMES]
    axes[0, 0].bar(VAR_DESCRIPTIONS, mae_values, color=colors)
    axes[0, 0].set_title('各变量MAE对比 (反标准化)', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('MAE')
    axes[0, 0].tick_params(axis='x', rotation=15)
    for i, v in enumerate(mae_values):
        axes[0, 0].text(i, v + max(mae_values) * 0.01, f'{v:.4f}', ha='center', va='bottom')

    # RMSE
    rmse_values = [metrics_dict[f'{v}_rmse'] for v in VAR_NAMES]
    axes[0, 1].bar(VAR_DESCRIPTIONS, rmse_values, color=colors)
    axes[0, 1].set_title('各变量RMSE对比 (反标准化)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].tick_params(axis='x', rotation=15)
    for i, v in enumerate(rmse_values):
        axes[0, 1].text(i, v + max(rmse_values) * 0.01, f'{v:.4f}', ha='center', va='bottom')

    # R²（y 轴固定在 [0,1] 方便跨模型对比）
    r2_values = [metrics_dict[f'{v}_r2'] for v in VAR_NAMES]
    axes[1, 0].bar(VAR_DESCRIPTIONS, r2_values, color=colors)
    axes[1, 0].set_title('各变量R²对比 (反标准化)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('R²')
    axes[1, 0].tick_params(axis='x', rotation=15)
    axes[1, 0].set_ylim(0, 1)   # R² 理论范围 [0,1]
    for i, v in enumerate(r2_values):
        axes[1, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom')

    # MAPE（百分比误差）
    mape_values = [metrics_dict[f'{v}_mape'] for v in VAR_NAMES]
    axes[1, 1].bar(VAR_DESCRIPTIONS, mape_values, color=colors)
    axes[1, 1].set_title('各变量MAPE对比 (反标准化)', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('MAPE (%)')
    axes[1, 1].tick_params(axis='x', rotation=15)
    for i, v in enumerate(mape_values):
        axes[1, 1].text(i, v + max(mape_values) * 0.01, f'{v:.2f}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison_denorm.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # ── 图 2：预测 vs 真实散点图 ──
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()

    for i, var_name in enumerate(VAR_NAMES):
        pred_var   = predictions_denorm[:, i]
        target_var = targets_denorm[:, i]

        if var_name in ['ssrd', 'fdir']:
            # 辐射通道：只绘制白天格点（夜间值为填充值，不代表实际辐射）
            day_mask   = masks > 0
            pred_plot  = pred_var[day_mask]
            target_plot = target_var[day_mask]
        else:
            pred_plot  = pred_var.flatten()
            target_plot = target_var.flatten()

        # 点数过多时随机采样 10000 个，避免绘图过慢
        if len(pred_plot) > 10000:
            sample_idx  = np.random.choice(len(pred_plot), 10000, replace=False)
            pred_plot   = pred_plot[sample_idx]
            target_plot = target_plot[sample_idx]

        axes[i].scatter(target_plot, pred_plot, alpha=0.5, s=1)   # 半透明小点，密度显示

        # 完美预测对角线（红色虚线）
        min_val = min(target_plot.min(), pred_plot.min())
        max_val = max(target_plot.max(), pred_plot.max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)

        axes[i].set_xlabel(f'真实值 {VAR_DESCRIPTIONS[i]} ({VAR_UNITS[i]})')
        axes[i].set_ylabel(f'预测值 {VAR_DESCRIPTIONS[i]} ({VAR_UNITS[i]})')
        axes[i].set_title(f'{VAR_DESCRIPTIONS[i]} (R²={metrics_dict[f"{var_name}_r2"]:.4f}) - 反标准化')
        axes[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'scatter_plots_denorm.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # ── 图 3：预测误差分布直方图 ──
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()

    for i, var_name in enumerate(VAR_NAMES):
        errors = predictions_denorm[:, i] - targets_denorm[:, i]   # 误差 = 预测 - 真实（正值=高估）

        if var_name in ['ssrd', 'fdir']:
            day_mask = masks > 0
            errors   = errors[day_mask]   # 辐射通道只统计白天误差
        else:
            errors = errors.flatten()

        axes[i].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[i].axvline(0, color='red', linestyle='--', linewidth=2)   # 零误差基准线
        axes[i].set_xlabel(f'预测误差 ({VAR_UNITS[i]}) - 反标准化')
        axes[i].set_ylabel('频次')
        axes[i].set_title(f'{VAR_DESCRIPTIONS[i]} 误差分布 (反标准化)')
        axes[i].grid(True, alpha=0.3)

        # 在图内显示误差均值与标准差（均值接近 0 说明无系统偏差）
        mean_error = np.mean(errors)
        std_error  = np.std(errors)
        axes[i].text(0.05, 0.95, f'均值: {mean_error:.4f}\n标准差: {std_error:.4f}',
                     transform=axes[i].transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'error_distributions_denorm.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📈 反标准化可视化图表已保存:")
    print(f"  - 指标对比图: metrics_comparison_denorm.png")
    print(f"  - 散点图: scatter_plots_denorm.png")
    print(f"  - 误差分布图: error_distributions_denorm.png")


def create_prediction_visualizations(predictions, targets, masks, metrics):
    """
    兼容性保留函数：基于归一化空间数据的可视化（当前为空实现）。
    若需对比归一化前后的误差分布，可在此补充实现。
    """
    pass


# =================== 主执行函数 ===================
if __name__ == "__main__":
    print("🚀 简化版NODE-SA-ConvLSTM预测程序 (含反标准化)")
    print(f"设备: {DEVICE}")

    try:
        result = predict_model()

        if result is not None:
            predictions, targets, masks, df_metrics, predictions_denorm, targets_denorm = result

            print(f"\n🎯 预测程序执行完成!")
            print(f"🏆 最终性能总结 (反标准化后):")

            # 按变量逐行打印核心指标（只展示有效样本的结果）
            for var in ['U10', 'V10', 'SSRD', 'FDIR']:
                row = df_metrics[df_metrics['Variable'] == var]
                if not row.empty and row.iloc[0]['N_Samples'] > 0:
                    mae   = row.iloc[0]['MAE']
                    rmse  = row.iloc[0]['RMSE']
                    r2    = row.iloc[0]['R2_Score']
                    units = row.iloc[0]['Units']
                    print(f"  {var} (反标准化): MAE={mae:.6f} {units}, RMSE={rmse:.6f} {units}, R²={r2:.6f}")

    except KeyboardInterrupt:
        # Ctrl+C 中断时给出友好提示，已保存的中间文件不受影响
        print(f"\n⚠️ 预测被用户中断")

    except Exception as e:
        print(f"\n❌ 预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()   # 打印完整堆栈，方便定位异常来源

    print(f"\n👋 程序结束")

