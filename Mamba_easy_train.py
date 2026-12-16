# =========================================================
#  Ultra‑Fast‑Mamba Weather – 完整训练脚本
#  参照 CNN‑GRU‑LSTM 版本重写，核心模型替换为 UltraFastMambaWeatherModel
# =========================================================
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR

# 🔄 模型导入
from model.Mamba_easy import UltraFastMambaWeatherModel

# ---------------------------------------------------------
#  PyTorch 环境优化
# ---------------------------------------------------------

torch.backends.cudnn.benchmark = True  # 卷积算法自动搜索
# matmul 精度：fast‑fp32 → medium 减少 vRAM
torch.set_float32_matmul_precision('medium')

# ---------------------------------------------------------
#  设备
# ---------------------------------------------------------
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = "./ultra_fast_mamba_weather_model_final.pth"

# ---------------------------------------------------------
#  固定数据与模型参数
# ---------------------------------------------------------
INPUT_CHANNELS = 8
OUTPUT_CHANNELS = 4
SEQ_LEN = 6
RAD_INDICES = [2, 3]
EPOCHS = 80  # Mamba 较轻，可适当减少

# -------------------- 超快 Mamba 训练超参 --------------------
BEST_PARAMS = {
    # 基础训练
    "lr": 1.2e-4,
    "weight_decay": 5e-5,
    "batch_size": 8,          # Mamba 参数少，可翻倍 batch
    "lr_scheduler": "cosine", # [cosine|step|plateau]
    "grad_clip": 1.0,
    # 损失函数 / 误差补偿
    "day_weight": 0.68,
    "night_weight": 0.22,
    "compensation_ratio": 0.48,
    "wind_weight": 3.8,
    # UltraFastMamba 专属
    "d_model": 128,
    "n_layers": 4,
    "dropout": 0.1,
    "height": 25,
    "width": 29,
}

print("🚀 Ultra‑Fast‑Mamba 气象预测训练程序")
print("=" * 80)

# =========================================================
#  数据集 – 滑动窗口
# =========================================================

class SlidingWindowDataset(Dataset):
    """与 CNN 版本保持一致 – 不做修改"""
    def __init__(self, X_path, Y_path, scaler_path, mask_path):
        print("加载滑动窗口数据 …")
        self.X = np.load(X_path).astype(np.float32)
        self.Y = np.load(Y_path).astype(np.float32)
        self.masks = np.load(mask_path).astype(np.float32)

        # 掩码长度对齐
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]
            else:
                last_mask = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                self.masks = np.concatenate([self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0)

        scaler_params = np.load(scaler_path, allow_pickle=True)
        self.main_params = scaler_params['main_params'].item()
        self.rad_indices = self.main_params['rad_indices']

        print(f"  X: {self.X.shape}  Y: {self.Y.shape}  Mask: {self.masks.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # [window, H, W, C]
        y = self.Y[idx]
        mask = self.masks[idx]
        x = np.transpose(x, (3, 0, 1, 2))   # [C, T, H, W]
        y = np.transpose(y, (2, 0, 1))      # [C, H, W]
        return torch.tensor(x), torch.tensor(y), torch.tensor(mask)

# =========================================================
#  MAE 辐射误差补偿器 (沿用)
# =========================================================

class MAERadiationErrorCompensator:
    def __init__(self, rad_indices=[2, 3], stability_threshold=5, compensation_ratio=0.48):
        self.rad_indices = rad_indices
        self.stability_threshold = stability_threshold
        self.compensation_ratio = compensation_ratio
        self.compensation_stages = []
        self.current_stage = 0
        self.error_history = {idx: [] for idx in rad_indices}
        self.stable_counts = {idx: 0 for idx in rad_indices}

    def check_error_stability(self, val_channel_losses):
        for idx in self.rad_indices:
            cur = val_channel_losses[idx].item()
            hist = self.error_history[idx]
            if hist and abs(cur - hist[-1]) < 1e-4:
                self.stable_counts[idx] += 1
            else:
                self.stable_counts[idx] = 0
            hist.append(cur)
            if len(hist) > 10:
                hist.pop(0)
        return min(self.stable_counts.values()) >= self.stability_threshold

    def activate_new_compensation_stage(self, pred, tgt, mask):
        new_bias = {}
        with torch.no_grad():
            mask_e = mask.unsqueeze(1)
            for idx in self.rad_indices:
                err = (pred[:, [idx]] - tgt[:, [idx]]) * mask_e
                pixels = mask_e.sum()
                if pixels > 0:
                    new_bias[idx] = (err.sum() / pixels).item() * self.compensation_ratio
        self.compensation_stages.append(new_bias)
        self.current_stage += 1
        self.error_history = {idx: [] for idx in self.rad_indices}
        self.stable_counts = {idx: 0 for idx in self.rad_indices}
        print(f"🎯 补偿阶段 {self.current_stage} 激活: {new_bias}")

    def apply_compensation(self, pred, mask):
        if not self.compensation_stages:
            return pred
        mask_e = mask.unsqueeze(1)
        out = pred.clone()
        for idx in self.rad_indices:
            bias = sum(stage.get(idx, 0) for stage in self.compensation_stages)
            if bias != 0:
                out[:, [idx]] = pred[:, [idx]] - bias * mask_e
        return out

    def get_info(self):
        return {
            "compensation_stages": self.compensation_stages,
            "current_stage": self.current_stage,
            "stability_threshold": self.stability_threshold,
            "compensation_ratio": self.compensation_ratio,
        }

# =========================================================
#  MAE 混合损失函数 (与原版一致)
# =========================================================

class MAEHybridLoss(nn.Module):
    def __init__(self, rad_indices=[2, 3], wind_indices=[0, 1], day_weight=0.68, night_weight=0.22, wind_weight=3.8):
        super().__init__()
        self.rad_indices = rad_indices
        self.wind_indices = wind_indices
        self.day_weight = day_weight
        self.night_weight = night_weight
        self.wind_weight = wind_weight
        self.mae = nn.L1Loss(reduction='none')

    def forward(self, pred, tgt, mask, return_individual=False):
        mask_e = mask.unsqueeze(1)
        losses = []
        for c in range(min(pred.size(1), tgt.size(1))):
            if c in self.rad_indices:
                day_mask = mask_e
                night_mask = 1.0 - mask_e
                day_loss = (self.mae(pred[:, c:c+1], tgt[:, c:c+1]) * day_mask).sum() / (day_mask.sum()+1e-8)
                night_loss = (self.mae(pred[:, c:c+1], tgt[:, c:c+1]) * night_mask).sum() / (night_mask.sum()+1e-8)
                loss_c = self.day_weight * day_loss + self.night_weight * night_loss
            else:
                loss_c = self.mae(pred[:, c:c+1], tgt[:, c:c+1]).mean()
            if c in self.wind_indices:
                loss_c *= self.wind_weight
            losses.append(loss_c)
        stack = torch.stack(losses)
        return (stack.mean(), stack, stack) if return_individual else (stack.mean(), stack)

# =========================================================
#  物理约束：夜间辐射固定值
# =========================================================

def apply_physics_constraints(pred, mask, rad_indices=[2, 3]):
    if pred.dim() > 4:
        B = pred.size(0)
        pred = pred.view(B, -1, pred.size(-2), pred.size(-1))
    out = pred.clone()
    mask_e = mask.unsqueeze(1)
    for idx in rad_indices:
        night_val = -2.0
        out[:, idx:idx+1] = torch.where(mask_e > 0, pred[:, idx:idx+1], night_val)
    return out

# =========================================================
#  主训练函数
# =========================================================

def train_mamba():
    # 数据加载
    train_set = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_train.npy",
        "./preprocessed_v5_sliding/Y_train.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy",
    )
    test_set = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_test.npy",
        "./preprocessed_v5_sliding/Y_test.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy",
    )

    train_loader = DataLoader(train_set, batch_size=BEST_PARAMS["batch_size"], shuffle=True,
                              num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=BEST_PARAMS["batch_size"], shuffle=False,
                             num_workers=8, pin_memory=True, drop_last=False, persistent_workers=True)

    # 模型
    model = UltraFastMambaWeatherModel(
        input_channels=INPUT_CHANNELS,
        output_channels=OUTPUT_CHANNELS,
        seq_len=SEQ_LEN,
        rad_indices=RAD_INDICES,
        d_model=BEST_PARAMS["d_model"],
        n_layers=BEST_PARAMS["n_layers"],
        dropout=BEST_PARAMS["dropout"],
        height=BEST_PARAMS["height"],
        width=BEST_PARAMS["width"],
    ).to(DEVICE)

    print("\n🔍 Ultra‑Fast‑Mamba 模型信息:")
    for k, v in model.get_model_info().items():
        print(f"  {k}: {v}")

    # 损失 & 补偿器
    criterion = MAEHybridLoss(
        rad_indices=RAD_INDICES,
        day_weight=BEST_PARAMS["day_weight"],
        night_weight=BEST_PARAMS["night_weight"],
        wind_weight=BEST_PARAMS["wind_weight"],
    )
    compensator = MAERadiationErrorCompensator(
        rad_indices=RAD_INDICES,
        compensation_ratio=BEST_PARAMS["compensation_ratio"],
    )

    # 优化器 & 调度器
    optimizer = optim.AdamW(model.parameters(), lr=BEST_PARAMS["lr"], weight_decay=BEST_PARAMS["weight_decay"], eps=1e-8)
    scheduler = (
        CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-7)
        if BEST_PARAMS["lr_scheduler"] == "cosine" else
        StepLR(optimizer, step_size=12, gamma=0.5)
        if BEST_PARAMS["lr_scheduler"] == "step" else
        ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=8)
    )

    # 训练记录
    best_val = float("inf")
    best_epoch = 0
    train_hist, val_hist = [], []
    start_all = time.time()

    print("\n🚀 开始 Ultra‑Fast‑Mamba 训练 …")
    print("=" * 80)

    for epoch in range(EPOCHS):
        t0 = time.time()
        # ---- 训练 ----
        model.train()
        sum_loss, sum_ch = 0.0, torch.zeros(4, device=DEVICE)
        for batch, (x, y, mask) in enumerate(train_loader):
            x, y, mask = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            pred_raw = model(x)
            pred_raw = pred_raw.view(pred_raw.size(0), -1, pred_raw.size(-2), pred_raw.size(-1)) if pred_raw.dim() > 4 else pred_raw
            pred_phys = apply_physics_constraints(pred_raw, mask, RAD_INDICES)
            pred_comp = compensator.apply_compensation(pred_phys, mask)
            loss, ch_loss = criterion(pred_comp, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), BEST_PARAMS["grad_clip"])
            optimizer.step()
            sum_loss += loss.item()
            sum_ch += ch_loss.detach()
        train_loss = sum_loss / len(train_loader)
        train_ch = sum_ch / len(train_loader)

        # ---- 验证 ----
        model.eval()
        val_sum, val_ch_sum = 0.0, torch.zeros(4, device=DEVICE)
        with torch.no_grad():
            for b, (x, y, mask) in enumerate(test_loader):
                x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
                pred_raw = model(x)
                pred_raw = pred_raw.view(pred_raw.size(0), -1, pred_raw.size(-2), pred_raw.size(-1)) if pred_raw.dim() > 4 else pred_raw
                pred_phys = apply_physics_constraints(pred_raw, mask, RAD_INDICES)
                if b == 0:
                    pred_tmp = compensator.apply_compensation(pred_phys, mask)
                    _, _, ind_mae = criterion(pred_tmp, y, mask, return_individual=True)
                    if compensator.check_error_stability(ind_mae):
                        compensator.activate_new_compensation_stage(pred_tmp, y, mask)
                pred_comp = compensator.apply_compensation(pred_phys, mask)
                v_loss, v_ch = criterion(pred_comp, y, mask)
                val_sum += v_loss.item()
                val_ch_sum += v_ch.detach()
        val_loss = val_sum / len(test_loader)
        val_ch = val_ch_sum / len(test_loader)

        # 调度器
        scheduler.step(val_loss) if isinstance(scheduler, ReduceLROnPlateau) else scheduler.step()

        # 记录
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
        # 日志
        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | {elapsed:.1f}s | Train {train_loss:.5f} | Val {val_loss:.5f} | Best {best_val:.5f} (Ep{best_epoch})")

    print("\n🎉 训练完成，总耗时 {:.1f} 分钟".format((time.time()-start_all)/80))
    return model, compensator, train_hist, val_hist

# ---------------------------------------------------------
#  CLI 入口
# ---------------------------------------------------------

if __name__ == "__main__":
    print("🎯 Ultra‑Fast‑Mamba 训练配置:")
    for k, v in BEST_PARAMS.items():
        print(f"  {k}: {v}")

    try:
        model, comp, train_h, val_h = train_mamba()
        np.savez(MODEL_SAVE_PATH.replace('.pth', '_history.npz'), train_history=train_h, val_history=val_h, best_params=BEST_PARAMS)
        print("📊 历史已保存")
    except KeyboardInterrupt:
        print("⏹️ 手动中断训练")
    except Exception as e:
        print(f"❌ 训练异常: {e}")
        import traceback; traceback.print_exc()
