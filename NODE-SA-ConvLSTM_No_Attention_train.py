import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR
import optuna
import time
from datetime import datetime

# 🔴 修正：导入无注意力机制模型
from model.NODE_ConvLSTM_No_Attention import NoAttentionODEConvLSTM

# 设置 PyTorch 显存优化
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('medium')

# 设备配置
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda")
MODEL_SAVE_PATH = "./no_attention_model_final.pth"

# 固定参数
INPUT_CHANNELS = 8  # 8个特征通道 (4主+4辅)
OUTPUT_CHANNELS = 4  # 4个预测目标
SEQ_LEN = 6
RAD_INDICES = [2, 3]  # ssrd, fdir
EPOCHS = 80  # 🔴 修改：增加到80轮，确保充分训练

# =================== 🔴 沿用主模型的最优超参数 ===================
BEST_PARAMS = {
    "lr": 5.61e-05,
    "weight_decay": 7.97e-05,
    "ode_time": 1.31,
    "hidden_dim": 32,
    "batch_size": 4,
    "lr_scheduler": "cosine",
    "grad_clip": 0.773,
    "day_weight": 0.655,
    "night_weight": 0.191,
    "compensation_ratio": 0.516,
    "wind_weight": 4.1,
    # 🔴 修改：保留num_layers和dropout，移除注意力相关参数
    "num_layers": 3,              # 多层架构层数
    "dropout": 0.1,               # Dropout率
    # ❌ 移除注意力相关参数
    # "num_heads": 16,
    # "use_temporal_attn": True,
    # "use_spatial_attn": True,
}

# =================== 滑动窗口数据集 ===================
class SlidingWindowDataset(Dataset):
    def __init__(self, X_path, Y_path, scaler_path, mask_path):
        """
        滑动窗口数据集
        加载预处理好的滑动窗口数据
        """
        print(f"加载滑动窗口数据...")

        # 加载预处理的滑动窗口数据
        self.X = np.load(X_path).astype(np.float32)  # [N, window_size, H, W, C]
        self.Y = np.load(Y_path).astype(np.float32)  # [N, H, W, C]
        self.masks = np.load(mask_path).astype(np.float32)  # [N, H, W] 或 [T, H, W]

        # 处理掩码维度匹配
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            # 如果掩码是原始时序格式 [T, H, W]，需要截取对应的部分
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]  # 截取前N个
            else:
                print(f"警告: 掩码长度({len(self.masks)})小于Y长度({len(self.Y)})")
                # 重复最后一个掩码
                last_mask = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                self.masks = np.concatenate([self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0)

        # 加载标准化参数
        scaler_params = np.load(scaler_path, allow_pickle=True)
        self.main_params = scaler_params['main_params'].item()
        self.aux_params = scaler_params['aux_params'].item()

        # 获取参数
        self.rad_indices = self.main_params['rad_indices']
        self.non_rad_indices = self.main_params['non_rad_indices']

        print(f"滑动窗口数据集加载完成:")
        print(f"  X形状: {self.X.shape}")  # [N, 6, 25, 29, 8]
        print(f"  Y形状: {self.Y.shape}")  # [N, 25, 29, 4]
        print(f"  Masks形状: {self.masks.shape}")  # [N, 25, 29]
        print(f"  样本数量: {len(self.X)}")
        print(f"  特征通道数: {self.X.shape[-1]}")
        print(f"  辐射通道索引: {self.rad_indices}")

        # 🔴 修复1：验证滑动窗口连续性
        if len(self.X) > 1:
            overlap_check = np.allclose(self.X[0, 1:], self.X[1, :-1], rtol=1e-5)
            print(f"  滑动窗口连续性: {'✅ 正常' if overlap_check else '❌ 异常'}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        """
        获取滑动窗口样本
        """
        x = self.X[idx]  # [window_size, H, W, C] = [6, 25, 29, 8]
        y = self.Y[idx]  # [H, W, C] = [25, 29, 4]
        mask = self.masks[idx]  # [H, W] = [25, 29]

        # 转换为模型需要的格式
        # 输入: [window_size, H, W, C] -> [C, window_size, H, W]
        x_transposed = np.transpose(x, (3, 0, 1, 2))  # [8, 6, 25, 29]

        # 输出: [H, W, C] -> [C, H, W]
        y_transposed = np.transpose(y, (2, 0, 1))  # [4, 25, 29]

        return (
            torch.FloatTensor(x_transposed),  # [8, 6, 25, 29]
            torch.FloatTensor(y_transposed),  # [4, 25, 29]
            torch.FloatTensor(mask)  # [25, 29]
        )


# 🔴 沿用主模型的MAERadiationErrorCompensator类
class MAERadiationErrorCompensator:
    """
    迭代MAE辐射通道误差补偿器 - 支持多阶段迭代补偿
    """

    def __init__(self, rad_indices=[2, 3], stability_threshold=5, compensation_ratio=0.5):
        self.rad_indices = rad_indices
        self.stability_threshold = stability_threshold  # 连续几轮固定后启动补偿
        self.compensation_ratio = compensation_ratio

        # 多阶段补偿管理
        self.compensation_stages = []  # 存储每个阶段的补偿值
        self.current_stage = 0

        # 误差稳定性跟踪
        self.error_history = {idx: [] for idx in rad_indices}
        self.stable_counts = {idx: 0 for idx in rad_indices}

        print(f"迭代MAE辐射误差补偿器初始化 (无注意力版本):")
        print(f"  稳定性阈值: 连续{stability_threshold}轮误差固定后启动补偿")
        print(f"  补偿比例: {compensation_ratio}")
        print(f"  支持无限迭代补偿")

    def check_error_stability(self, val_channel_losses):
        """检查误差是否连续5轮稳定"""
        for channel_idx in self.rad_indices:
            current_loss = val_channel_losses[channel_idx].item()
            history = self.error_history[channel_idx]

            if len(history) >= 1:
                # 检查是否与上一轮误差相同（精度到小数点后4位）
                if abs(current_loss - history[-1]) < 1e-4:
                    self.stable_counts[channel_idx] += 1
                else:
                    self.stable_counts[channel_idx] = 0

            history.append(current_loss)
            # 只保留最近10轮的历史
            if len(history) > 10:
                history.pop(0)

        # 检查是否所有辐射通道都稳定
        min_stable_count = min(self.stable_counts.values())
        if min_stable_count >= self.stability_threshold:
            return True
        return False

    def activate_new_compensation_stage(self, pred, target, mask):
        """激活新的补偿阶段"""
        new_stage_bias = {}

        with torch.no_grad():
            mask_expanded = mask.unsqueeze(1)
            for channel_idx in self.rad_indices:
                # 基于当前状态计算新的偏差
                error = (pred[:, [channel_idx]] - target[:, [channel_idx]]) * mask_expanded
                day_pixels = mask_expanded.sum()

                if day_pixels > 0:
                    avg_bias = (error.sum() / day_pixels).item()
                    new_stage_bias[channel_idx] = avg_bias * self.compensation_ratio

        # 添加新阶段
        self.compensation_stages.append(new_stage_bias)
        self.current_stage += 1

        # 重置稳定性计数
        for idx in self.rad_indices:
            self.stable_counts[idx] = 0
            self.error_history[idx] = []

        print(f"\n🎯 第{self.current_stage}轮迭代补偿已激活! (无注意力版本)")
        for idx in self.rad_indices:
            channel_name = "ssrd" if idx == 2 else "fdir"
            bias_val = new_stage_bias.get(idx, 0)
            print(f"  {channel_name} - 新增偏差: {bias_val:.6f}")

        # 打印累积补偿
        total_compensations = {}
        for idx in self.rad_indices:
            total_compensations[idx] = sum(stage.get(idx, 0) for stage in self.compensation_stages)
            channel_name = "ssrd" if idx == 2 else "fdir"
            print(f"  {channel_name} - 累积偏差: {total_compensations[idx]:.6f}")

    def apply_compensation(self, pred, mask):
        """应用累积的多阶段补偿"""
        if not self.compensation_stages:
            return pred

        compensated_pred = pred.clone()
        mask_expanded = mask.unsqueeze(1)

        for channel_idx in self.rad_indices:
            # 累积所有阶段的补偿
            total_bias = sum(stage.get(channel_idx, 0) for stage in self.compensation_stages)

            if total_bias != 0:
                day_region = mask_expanded[:, 0:1]
                compensated_pred[:, [channel_idx]] = (
                        pred[:, [channel_idx]] - total_bias * day_region
                )

        return compensated_pred

    def get_compensation_info(self):
        """获取补偿信息"""
        return {
            "compensation_stages": self.compensation_stages.copy(),
            "current_stage": self.current_stage,
            "stability_threshold": self.stability_threshold,
            "compensation_ratio": self.compensation_ratio,
            "stable_counts": self.stable_counts.copy()
        }

    def update_epoch(self, epoch):
        """更新当前epoch - 迭代版本中不需要特殊处理"""
        pass  # 迭代版本不需要基于epoch的触发逻辑


# =================== MAE混合损失函数 ===================
class MAEHybridLoss(nn.Module):
    def __init__(self, rad_indices=[2, 3], wind_indices=[0, 1], day_weight=0.7, night_weight=0.3, wind_weight=1.0):
        super().__init__()
        self.rad_indices = rad_indices
        self.wind_indices = wind_indices
        self.day_weight = day_weight
        self.night_weight = night_weight
        self.wind_weight = wind_weight
        self.mae = nn.L1Loss(reduction='none')  # 使用MAE替代MSE

    def forward(self, pred, target, mask, return_individual_mae=False):
        """
        MAE混合损失函数
        """
        mae_losses = []

        mask_expanded = mask.unsqueeze(1)  # [B, 1, H, W]

        # 计算每个通道的损失
        for c in range(min(pred.size(1), target.size(1))):
            if c in self.rad_indices:
                # 辐射通道区分日夜处理
                day_mask = mask_expanded
                mae_day_loss = self.mae(pred[:, c:c + 1], target[:, c:c + 1]) * day_mask
                mae_day_loss = mae_day_loss.sum() / (day_mask.sum() + 1e-8)

                night_mask = 1.0 - mask_expanded
                mae_night_loss = self.mae(pred[:, c:c + 1], target[:, c:c + 1]) * night_mask
                mae_night_loss = mae_night_loss.sum() / (night_mask.sum() + 1e-8)

                mae_channel_loss = self.day_weight * mae_day_loss + self.night_weight * mae_night_loss
            else:
                # 非辐射通道
                mae_channel_loss = torch.mean(self.mae(pred[:, c:c + 1], target[:, c:c + 1]))

            if c in self.wind_indices:
                mae_channel_loss = self.wind_weight * mae_channel_loss
            mae_losses.append(mae_channel_loss)

        # 返回总损失和各通道损失
        total_mae_loss = torch.stack(mae_losses).mean()
        mae_channel_losses = torch.stack(mae_losses)

        if return_individual_mae:
            return total_mae_loss, mae_channel_losses, mae_channel_losses  # MAE版本中两个相同
        else:
            return total_mae_loss, mae_channel_losses


# =================== 物理约束函数 ===================
def apply_physics_constraints(pred, mask, rad_indices=[2, 3]):
    """
    对预测结果应用物理约束
    """
    # 检查并修复维度问题
    if len(pred.shape) > 4:
        B = pred.size(0)
        pred = pred.reshape(B, -1, pred.size(-2), pred.size(-1))

    # 创建结果张量
    B, C, H, W = pred.shape
    result = pred.clone()

    # 扩展太阳掩码
    mask_expanded = mask.unsqueeze(1)  # [B, 1, H, W]

    # 处理所有通道
    for c in rad_indices:
        # 🔴 新逻辑：适应归一化数据
        day_region = mask_expanded[:, 0:1]
        night_region = 1 - day_region

        # 🔴 修改：对于归一化数据，夜间设为固定负值（与预处理一致）
        night_value = -2.0
        result[:, c:c + 1] = torch.where(day_region > 0, pred[:, c:c + 1], night_value)

    return result


# =================== 主训练函数 ===================
def train_no_attention_full_epochs():
    """无注意力机制模型完整训练"""

    # 使用滑动窗口数据集
    train_set = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_train.npy",
        "./preprocessed_v5_sliding/Y_train.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy"
    )
    test_set = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_test.npy",
        "./preprocessed_v5_sliding/Y_test.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy"
    )

    # ✅ 添加这个关键验证
    print("🔍 检查训练数据中的辐射真实值...")

    # 检查第一个batch
    temp_loader = DataLoader(train_set, batch_size=4, shuffle=False)
    model_input, y, true_mask = next(iter(temp_loader))

    print(f"批次数据形状: X={model_input.shape}, Y={y.shape}, Mask={true_mask.shape}")

    # 检查前几个样本的辐射真实值
    for i in range(min(3, len(y))):
        mask_sample = true_mask[i]
        day_pixels = torch.sum(mask_sample > 0)

        if day_pixels > 0:
            ssrd_vals = y[i, 2][mask_sample > 0]  # ssrd通道
            fdir_vals = y[i, 3][mask_sample > 0]  # fdir通道

            print(f"训练样本{i} (白天像素{day_pixels}):")
            print(f"  SSRD真实值: min={ssrd_vals.min():.3f}, max={ssrd_vals.max():.3f}, mean={ssrd_vals.mean():.3f}")
            print(f"  FDIR真实值: min={fdir_vals.min():.3f}, max={fdir_vals.max():.3f}, mean={fdir_vals.mean():.3f}")

            # 关键检查
            if torch.all(ssrd_vals == 0) and torch.all(fdir_vals == 0):
                print(f"  ❌ 警告：训练样本{i}辐射值仍然全为0！数据修复可能失败")
                raise ValueError("训练数据中辐射值异常，请检查预处理结果")
            else:
                print(f"  ✅ 训练样本{i}辐射值正常，数据修复成功")
        else:
            print(f"训练样本{i}: 夜间时刻")

    print("数据验证通过，开始正式训练...\n")

    # 🔴 修改：使用更高效的数据加载设置
    train_loader = DataLoader(
        train_set,
        batch_size=BEST_PARAMS["batch_size"],
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,  # 确保batch大小一致
        persistent_workers=True
    )
    test_loader = DataLoader(
        test_set,
        batch_size=BEST_PARAMS["batch_size"],
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True
    )

    # 🔴 关键修改：初始化无注意力机制模型
    model = NoAttentionODEConvLSTM(
        input_channels=INPUT_CHANNELS,
        hidden_dim=BEST_PARAMS["hidden_dim"],
        output_channels=OUTPUT_CHANNELS,
        seq_len=SEQ_LEN,
        ode_time=BEST_PARAMS["ode_time"],
        num_layers=BEST_PARAMS["num_layers"],
        dropout=BEST_PARAMS["dropout"],
        rad_indices=RAD_INDICES
    ).to(DEVICE)

    print(f"\n🔍 无注意力机制模型信息:")
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  ConvLSTM: ✅ 启用")
    print(f"  NODE: ✅ 启用")
    print(f"  时间注意力: ❌ 已移除")
    print(f"  空间注意力: ❌ 已移除")
    print(f"  物理约束: ✅ 启用")

    # 🔴 修改：MAE误差补偿器 - 使用最优compensation_ratio
    error_compensator = MAERadiationErrorCompensator(
        rad_indices=RAD_INDICES,
        stability_threshold=5,  # 连续5轮稳定后启动补偿
        compensation_ratio=BEST_PARAMS["compensation_ratio"]
    )

    # MAE混合损失函数
    criterion = MAEHybridLoss(
        rad_indices=RAD_INDICES,
        day_weight=BEST_PARAMS["day_weight"],
        night_weight=BEST_PARAMS["night_weight"],
        wind_weight=BEST_PARAMS["wind_weight"]
    )

    # 优化器配置
    optimizer = optim.AdamW(
        model.parameters(),
        lr=BEST_PARAMS["lr"],
        weight_decay=BEST_PARAMS["weight_decay"],
        eps=1e-8
    )

    # 学习率调度器
    if BEST_PARAMS["lr_scheduler"] == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-7)
    elif BEST_PARAMS["lr_scheduler"] == "step":
        scheduler = StepLR(optimizer, step_size=12, gamma=0.5)
    else:
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=8)

    # 训练历史记录
    train_history = []
    val_history = []
    best_val_loss = float('inf')
    best_epoch = 0

    print(f"\n🚀 开始无注意力机制完整训练 (跑满{EPOCHS}轮)")
    print("=" * 60)

    training_start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        # 更新补偿器的epoch
        error_compensator.update_epoch(epoch)

        # =================== 训练阶段 ===================
        model.train()
        train_total = 0.0
        train_channel_losses = torch.zeros(4).to(DEVICE)
        train_batches = 0

        for batch_idx, (model_input, y, true_mask) in enumerate(train_loader):
            # 数据移到GPU
            model_input = model_input.to(DEVICE, non_blocking=True)  # [B, 8, 6, 25, 29]
            y = y.to(DEVICE, non_blocking=True)  # [B, 4, 25, 29]
            true_mask = true_mask.to(DEVICE, non_blocking=True)  # [B, 25, 29]

            optimizer.zero_grad()

            # 前向传播
            raw_pred = model(model_input)

            # 调整维度
            if len(raw_pred.shape) > 4:
                raw_pred = raw_pred.reshape(raw_pred.size(0), -1, raw_pred.size(-2), raw_pred.size(-1))

            # 应用物理约束
            pred = apply_physics_constraints(raw_pred, true_mask, RAD_INDICES)

            # 应用误差补偿（如果已激活）
            compensated_pred = error_compensator.apply_compensation(pred, true_mask)

            # 计算损失
            total_loss, channel_losses = criterion(compensated_pred, y, true_mask)

            # 反向传播
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), BEST_PARAMS["grad_clip"])
            optimizer.step()

            # 累计损失
            train_total += total_loss.item()
            train_channel_losses += channel_losses.detach()
            train_batches += 1

        # 计算训练平均损失
        train_loss = train_total / train_batches
        train_channel_losses /= train_batches

        # =================== 验证阶段 ===================
        model.eval()
        val_total = 0.0
        val_channel_losses = torch.zeros(4).to(DEVICE)
        val_batches = 0

        with torch.no_grad():
            for batch_idx, (model_input, y, mask) in enumerate(test_loader):
                model_input = model_input.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                mask = mask.to(DEVICE, non_blocking=True)

                raw_pred = model(model_input)

                # 调整维度
                if len(raw_pred.shape) > 4:
                    raw_pred = raw_pred.reshape(raw_pred.size(0), -1, raw_pred.size(-2), raw_pred.size(-1))

                pred = apply_physics_constraints(raw_pred, mask, RAD_INDICES)

                # 检查是否需要启动新补偿（在第一个batch中检查）
                if batch_idx == 0:
                    # 先应用现有补偿
                    compensated_pred = error_compensator.apply_compensation(pred, mask)

                    # 计算补偿后的损失用于稳定性检测
                    _, _, mae_channel_losses = criterion(
                        compensated_pred, y, mask, return_individual_mae=True
                    )

                    # 检查误差稳定性，决定是否启动新补偿
                    if error_compensator.check_error_stability(mae_channel_losses):
                        error_compensator.activate_new_compensation_stage(compensated_pred, y, mask)

                # 应用累积补偿
                compensated_pred = error_compensator.apply_compensation(pred, mask)

                # 重新计算损失
                total_loss, channel_losses = criterion(compensated_pred, y, mask)

                val_total += total_loss.item()
                val_channel_losses += channel_losses.detach()
                val_batches += 1

        # 计算验证平均损失
        val_loss = val_total / val_batches
        val_channel_losses /= val_batches

        # 记录历史
        train_history.append(train_loss)
        val_history.append(val_loss)

        # 更新最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1

        epoch_time = time.time() - epoch_start_time

        # 打印进度
        print(f"\nEpoch {epoch + 1:02d}/{EPOCHS} | Time: {epoch_time:.1f}s")
        print(f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        # 显示是否为最佳
        if val_loss == best_val_loss:
            print(f"✅ 新的最佳验证损失! (之前最佳: Epoch {best_epoch})")

        # 显示补偿状态
        if error_compensator.current_stage > 0:
            print(f"🔄 迭代补偿: 第{error_compensator.current_stage}阶段")

            # 显示稳定性计数
            stability_info = []
            for idx in error_compensator.rad_indices:
                channel_name = "ssrd" if idx == 2 else "fdir"
                stable_count = error_compensator.stable_counts[idx]
                stability_info.append(f"{channel_name}:{stable_count}/{error_compensator.stability_threshold}")
            print(f"稳定性: {' | '.join(stability_info)}")

        # 分通道损失
        channel_names = ['u10', 'v10', 'ssrd', 'fdir']
        train_str = " | ".join([f"{name}: {loss:.4f}" for name, loss in zip(channel_names, train_channel_losses)])
        val_str = " | ".join([f"{name}: {loss:.4f}" for name, loss in zip(channel_names, val_channel_losses)])
        print(f"Train: {train_str}")
        print(f"Val:   {val_str}")

        # 更新学习率调度器
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        # 每10轮检查梯度和学习率
        if epoch % 10 == 0:
            # 检查梯度范数
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5

            current_lr = optimizer.param_groups[0]['lr']
            print(f"梯度范数: {total_norm:.4f} | 学习率: {current_lr:.2e}")

        # 每10轮或最后一轮保存一次模型
        if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
            checkpoint_path = MODEL_SAVE_PATH.replace('.pth', f'_epoch_{epoch + 1}.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'error_compensator': error_compensator.get_compensation_info(),
                'hyperparams': BEST_PARAMS,
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'channel_losses': val_channel_losses.cpu().numpy(),
                'train_history': train_history,
                'val_history': val_history,
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch,
                # 🔴 修改：无注意力机制模型配置
                'model_config': {
                    'input_channels': INPUT_CHANNELS,
                    'hidden_dim': BEST_PARAMS["hidden_dim"],
                    'output_channels': OUTPUT_CHANNELS,
                    'seq_len': SEQ_LEN,
                    'rad_indices': RAD_INDICES,
                    'ode_time': BEST_PARAMS["ode_time"],
                    'num_layers': BEST_PARAMS["num_layers"],
                    'dropout': BEST_PARAMS["dropout"],
                    # ❌ 注意力相关参数已移除
                    'attention_enabled': False  # 🔴 标记注意力已禁用
                }
            }, checkpoint_path)
            print(f"💾 模型已保存: {checkpoint_path}")

    # 保存最终模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'error_compensator': error_compensator.get_compensation_info(),
        'hyperparams': BEST_PARAMS,
        'epoch': EPOCHS,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'channel_losses': val_channel_losses.cpu().numpy(),
        'train_history': train_history,
        'val_history': val_history,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        # 🔴 修改：无注意力机制模型配置
        'model_config': {
            'input_channels': INPUT_CHANNELS,
            'hidden_dim': BEST_PARAMS["hidden_dim"],
            'output_channels': OUTPUT_CHANNELS,
            'seq_len': SEQ_LEN,
            'rad_indices': RAD_INDICES,
            'ode_time': BEST_PARAMS["ode_time"],
            'num_layers': BEST_PARAMS["num_layers"],
            'dropout': BEST_PARAMS["dropout"],
            # ❌ 注意力相关参数已移除
            'attention_enabled': False  # 🔴 标记注意力已禁用
        }
    }, MODEL_SAVE_PATH)

    total_training_time = time.time() - training_start_time

    # 完成训练
    print(f"\n🎉 无注意力机制训练完成!")
    print("=" * 60)
    print(f"总训练时间: {total_training_time / 60:.1f} 分钟")
    print(f"最终验证损失: {val_loss:.6f}")
    print(f"最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
    print(f"最终模型已保存: {MODEL_SAVE_PATH}")

    # 显示最终补偿状态
    if error_compensator.current_stage > 0:
        print(f"\n📊 最终补偿状态:")
        print(f"  补偿阶段数: {error_compensator.current_stage}")
        total_compensations = {}
        for idx in error_compensator.rad_indices:
            total_compensations[idx] = sum(stage.get(idx, 0) for stage in error_compensator.compensation_stages)
            channel_name = "ssrd" if idx == 2 else "fdir"
            print(f"  {channel_name} - 累积补偿: {total_compensations[idx]:.6f}")

    # 训练损失趋势分析
    print(f"\n📈 训练趋势分析:")
    print(f"  初始训练损失: {train_history[0]:.6f}")
    print(f"  最终训练损失: {train_history[-1]:.6f}")
    print(f"  初始验证损失: {val_history[0]:.6f}")
    print(f"  最终验证损失: {val_history[-1]:.6f}")

    # 计算损失改善
    train_improvement = ((train_history[0] - train_history[-1]) / train_history[0]) * 100
    val_improvement = ((val_history[0] - val_history[-1]) / val_history[0]) * 100

    print(f"  训练损失改善: {train_improvement:.1f}%")
    print(f"  验证损失改善: {val_improvement:.1f}%")

    print(f"\n🔴 无注意力机制模型特点:")
    print(f"  ✅ 保留ConvLSTM时序建模")
    print(f"  ✅ 保留NODE连续时间建模")
    print(f"  ❌ 移除时间注意力机制")
    print(f"  ❌ 移除空间注意力机制")
    print(f"  ✅ 保留物理约束")
    print(f"  📊 验证注意力机制的重要性")

    return model, error_compensator, train_history, val_history


# ----------------- 主执行入口 -----------------
if __name__ == "__main__":
    print("🎯 无注意力机制消融实验参数配置:")
    for key, value in BEST_PARAMS.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2e}")
        else:
            print(f"  {key}: {value}")

    print("\n🔴 无注意力机制消融实验特点:")
    print(f"  ✅ 保留ConvLSTM时序建模")
    print(f"  ✅ 保留NODE连续时间建模")
    print(f"  ❌ 完全移除注意力机制")
    print(f"  📊 验证注意力的重要性")

    print("\n🚀 无注意力机制完整训练开始!")
    print(f"设备: {DEVICE}")
    print(f"输入通道: {INPUT_CHANNELS} (4主+4辅)")
    print(f"输出通道: {OUTPUT_CHANNELS}")
    print(f"序列长度: {SEQ_LEN}")
    print(f"辐射通道: {RAD_INDICES}")
    print(f"训练轮数: {EPOCHS}")

    try:
        # 开始完整训练
        model, error_compensator, train_history, val_history = train_no_attention_full_epochs()

        # 训练完成后的额外分析
        print(f"\n📊 最终统计:")
        print(f"   - 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 保存训练历史
        history_save_path = MODEL_SAVE_PATH.replace('.pth', '_history.npz')
        np.savez(history_save_path,
                 train_history=train_history,
                 val_history=val_history,
                 best_params=BEST_PARAMS)
        print(f"   - 训练历史已保存: {history_save_path}")

    except KeyboardInterrupt:
        print("\n⚠️ 训练被用户中断")

    except Exception as e:
        print(f"\n❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n🎉 无注意力机制训练程序执行完成!")
