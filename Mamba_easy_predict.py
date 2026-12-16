# =========================================================
#  Ultra‑Fast‑Mamba Weather – 预测脚本 (含反标准化)
#  参照 COA-CNN-LSTM 版本，输出真实物理值的评估指标
# =========================================================
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 导入Ultra-Fast-Mamba模型定义
from model.Mamba_easy import UltraFastMambaWeatherModel

# 设备配置
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./ultra_fast_mamba_weather_model_final.pth"

# 固定参数
INPUT_CHANNELS = 8
OUTPUT_CHANNELS = 4
SEQ_LEN = 6
RAD_INDICES = [2, 3]  # SSRD和FDIR的索引

# 变量信息
VAR_NAMES = ['u10', 'v10', 'ssrd', 'fdir']
VAR_UNITS = ['m/s', 'm/s', 'J/m²', 'J/m²']
VAR_DESCRIPTIONS = ['10米风速U分量', '10米风速V分量', '太阳辐射', '直射辐射']

print("🚀 Ultra‑Fast‑Mamba气象预测推理程序 (含反标准化)")
print("=" * 60)


# =================== 滑动窗口数据集 ===================
class SlidingWindowDataset(Dataset):
    def __init__(self, X_path, Y_path, scaler_path, mask_path):
        print(f"加载推理数据集...")

        self.X = np.load(X_path).astype(np.float32)
        self.Y = np.load(Y_path).astype(np.float32)
        self.masks = np.load(mask_path).astype(np.float32)

        # 处理掩码维度匹配
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]
            else:
                print(f"警告: 掩码长度({len(self.masks)})小于Y长度({len(self.Y)})")
                last_mask = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                self.masks = np.concatenate([self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0)

        # 🔴 修正：根据实际的标准化参数结构加载
        scaler_params = np.load(scaler_path, allow_pickle=True)
        self.main_params = scaler_params['main_params'].item()
        self.aux_params = scaler_params['aux_params'].item()

        # 根据实际结构获取标准化参数
        self.day_means = self.main_params['day_means']  # 白天均值: [0, 0, 47.21, 31.67]
        self.day_stds = self.main_params['day_stds']  # 白天标准差: [0, 0, 52.11, 41.80]
        self.non_rad_means = self.main_params['non_rad_means']  # 非辐射均值: [-0.47, 0.11, 0, 0]
        self.non_rad_stds = self.main_params['non_rad_stds']  # 非辐射标准差: [1.38, 1.95, 0, 0]
        self.rad_indices = self.main_params['rad_indices']  # [2, 3]
        self.non_rad_indices = self.main_params['non_rad_indices']  # [0, 1]

        print(f"📊 标准化参数信息:")
        print(f"  辐射通道索引: {self.rad_indices}")
        print(f"  非辐射通道索引: {self.non_rad_indices}")
        for i, var_name in enumerate(VAR_NAMES):
            if i in self.rad_indices:
                print(f"  {var_name} (辐射): day_mean={self.day_means[i]:.6f}, day_std={self.day_stds[i]:.6f}")
            else:
                print(f"  {var_name} (非辐射): mean={self.non_rad_means[i]:.6f}, std={self.non_rad_stds[i]:.6f}")

        print(f"推理数据集加载完成:")
        print(f"  X形状: {self.X.shape}")
        print(f"  Y形状: {self.Y.shape}")
        print(f"  Masks形状: {self.masks.shape}")
        print(f"  样本数量: {len(self.X)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # [window_size, H, W, C]
        y = self.Y[idx]  # [H, W, C]
        # ⚠️ 掩码应与 Y[idx] 对齐
        true_mask_idx = min(idx + SEQ_LEN, len(self.masks) - 1)
        mask = self.masks[true_mask_idx]

        # 转换维度
        x_transposed = np.transpose(x, (3, 0, 1, 2))  # [C, window_size, H, W]
        y_transposed = np.transpose(y, (2, 0, 1))  # [C, H, W]

        return (
            torch.FloatTensor(x_transposed),
            torch.FloatTensor(y_transposed),
            torch.FloatTensor(mask),
            idx  # 返回索引用于追踪
        )

    def denormalize_all_channels(self, data):
        """根据实际标准化参数结构反标准化所有通道的数据"""
        if isinstance(data, torch.Tensor):
            data = data.cpu().numpy()

        denormalized = data.copy()

        for i in range(min(data.shape[1], len(VAR_NAMES))):
            if i in self.rad_indices:  # 辐射通道：使用day_means和day_stds
                mean = self.day_means[i]
                std = self.day_stds[i]
                if std > 0:  # 避免除以0
                    denormalized[:, i] = data[:, i] * std + mean
                    print(f"    反标准化通道{i}({VAR_NAMES[i]}): mean={mean:.6f}, std={std:.6f}")
            elif i in self.non_rad_indices:  # 非辐射通道：使用non_rad_means和non_rad_stds
                mean = self.non_rad_means[i]
                std = self.non_rad_stds[i]
                if std > 0:  # 避免除以0
                    denormalized[:, i] = data[:, i] * std + mean
                    print(f"    反标准化通道{i}({VAR_NAMES[i]}): mean={mean:.6f}, std={std:.6f}")

        return denormalized


# =================== MAE辐射误差补偿器 ===================
class MAERadiationErrorCompensator:
    def __init__(self, rad_indices=[2, 3], stability_threshold=5, compensation_ratio=0.48):
        self.rad_indices = rad_indices
        self.stability_threshold = stability_threshold
        self.compensation_ratio = compensation_ratio
        self.compensation_stages = []
        self.current_stage = 0
        self.error_history = {idx: [] for idx in rad_indices}
        self.stable_counts = {idx: 0 for idx in rad_indices}

        print(f"📊 初始化误差补偿器:")
        print(f"  补偿阶段数: {self.current_stage}")
        print(f"  辐射通道: {self.rad_indices}")
        print(f"  补偿比例: {self.compensation_ratio}")

    def apply_compensation(self, pred, mask):
        if not self.compensation_stages:
            return pred

        compensated_pred = pred.clone()
        mask_expanded = mask.unsqueeze(1)

        for channel_idx in self.rad_indices:
            total_bias = sum(stage.get(channel_idx, 0) for stage in self.compensation_stages)

            if total_bias != 0:
                day_region = mask_expanded[:, 0:1]
                compensated_pred[:, [channel_idx]] = (
                        pred[:, [channel_idx]] - total_bias * day_region
                )

        return compensated_pred

    def load_compensation_stages(self, stages):
        """加载预训练的补偿阶段"""
        self.compensation_stages = stages
        self.current_stage = len(stages)
        print(f"🎯 加载了 {len(stages)} 个补偿阶段")


# =================== 物理约束函数 ===================
def apply_physics_constraints(pred, mask, rad_indices=[2, 3], night_value=-2.0):
    if len(pred.shape) > 4:
        B = pred.size(0)
        pred = pred.reshape(B, -1, pred.size(-2), pred.size(-1))

    mask_expanded = mask.unsqueeze(1)  # [B, 1, H, W]

    for c in rad_indices:
        pred[:, c:c+1] = torch.where(mask_expanded > 0, pred[:, c:c+1], night_value)

    return pred



# =================== 指标计算函数（含反标准化）===================
def calculate_comprehensive_metrics_with_denorm(predictions, targets, masks, dataset, rad_indices=[2, 3]):
    """计算全面的评估指标（包含反标准化）"""

    # 确保输入是numpy数组
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.cpu().numpy()

    print(f"📊 计算评估指标（含反标准化）...")
    print(f"  预测数据形状: {predictions.shape}")
    print(f"  真实数据形状: {targets.shape}")
    print(f"  掩码数据形状: {masks.shape}")

    # 🔴 关键：反标准化预测值和目标值
    print(f"🔄 开始反标准化...")
    print(f"  反标准化前预测值范围:")
    for i, var_name in enumerate(VAR_NAMES):
        if i < predictions.shape[1]:
            print(f"    {var_name}: [{predictions[:, i].min():.6f}, {predictions[:, i].max():.6f}]")

    predictions_denorm = dataset.denormalize_all_channels(predictions)
    targets_denorm = dataset.denormalize_all_channels(targets)

    print(f"✅ 反标准化完成")
    print(f"  反标准化后预测值范围:")
    for i, var_name in enumerate(VAR_NAMES):
        if i < predictions_denorm.shape[1]:
            print(f"    {var_name}: [{predictions_denorm[:, i].min():.6f}, {predictions_denorm[:, i].max():.6f}]")

    channel_names = VAR_NAMES
    metrics_results = []

    for channel_idx in range(min(predictions_denorm.shape[1], targets_denorm.shape[1])):
        channel_name = channel_names[channel_idx] if channel_idx < len(channel_names) else f'channel_{channel_idx}'

        # 🔴 使用反标准化后的数据计算指标
        pred_channel = predictions_denorm[:, channel_idx].flatten()
        target_channel = targets_denorm[:, channel_idx].flatten()

        # 处理辐射通道（只计算白天数据）
        if channel_idx in rad_indices:
            masks_flat = masks.flatten()
            day_mask = masks_flat > 0

            if np.sum(day_mask) > 0:
                pred_day = pred_channel[day_mask]
                target_day = target_channel[day_mask]

                # 过滤有效数据
                valid_mask = ~(np.isnan(pred_day) | np.isnan(target_day) |
                               np.isinf(pred_day) | np.isinf(target_day))

                if np.sum(valid_mask) > 0:
                    pred_valid = pred_day[valid_mask]
                    target_valid = target_day[valid_mask]

                    # 计算指标
                    mae = mean_absolute_error(target_valid, pred_valid)
                    rmse = np.sqrt(mean_squared_error(target_valid, pred_valid))
                    r2 = r2_score(target_valid, pred_valid)
                    correlation, _ = pearsonr(target_valid, pred_valid)
                    bias = np.mean(pred_valid - target_valid)

                    # 相对误差
                    mape = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100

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

        # 处理风速通道（全部数据，也进行反标准化）
        else:
            # 过滤有效数据
            valid_mask = ~(np.isnan(pred_channel) | np.isnan(target_channel) |
                           np.isinf(pred_channel) | np.isinf(target_channel))

            if np.sum(valid_mask) > 0:
                pred_valid = pred_channel[valid_mask]
                target_valid = target_channel[valid_mask]

                # 计算指标
                mae = mean_absolute_error(target_valid, pred_valid)
                rmse = np.sqrt(mean_squared_error(target_valid, pred_valid))
                r2 = r2_score(target_valid, pred_valid)
                correlation, _ = pearsonr(target_valid, pred_valid)
                bias = np.mean(pred_valid - target_valid)

                # 相对误差
                mape = np.mean(np.abs((target_valid - pred_valid) / (target_valid + 1e-8))) * 100

                n_samples = len(pred_valid)
                data_type = "all_data"

                print(f"  {channel_name} (全部,反标准化): {n_samples:,} 样本, MAE={mae:.6f}, RMSE={rmse:.6f}")
            else:
                mae = rmse = r2 = correlation = bias = mape = 0.0
                n_samples = 0
                data_type = "no_valid_data"
                print(f"  {channel_name}: 无有效数据")

        # 保存结果
        metrics_results.append({
            'Variable': channel_name.upper(),
            'Channel_Index': channel_idx,
            'Data_Type': data_type,
            'N_Samples': n_samples,
            'MAE': mae,
            'RMSE': rmse,
            'R2_Score': r2,
            'Correlation': correlation,
            'Bias': bias,
            'MAPE_Percent': mape,
            'Units': VAR_UNITS[channel_idx] if channel_idx < len(VAR_UNITS) else 'unknown',
            'Denormalized': 'Yes'  # 现在所有通道都反标准化了
        })

    return metrics_results, predictions_denorm, targets_denorm


# =================== 主预测函数 ===================
def predict_ultra_fast_mamba():
    """Ultra-Fast-Mamba模型预测主函数（含反标准化）"""
    USE_PHYSICS = False  # 是否应用夜间物理约束
    USE_COMPENSATOR = False  # 暂时关闭误差补偿以对齐对比

    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型文件未找到: {MODEL_PATH}")

    print(f"📁 加载Ultra-Fast-Mamba模型: {MODEL_PATH}")

    # 由于Mamba训练脚本只保存了state_dict，我们需要使用默认配置创建模型
    # 这些参数应该与训练时保持一致
    BEST_PARAMS = {
        "d_model": 128,
        "n_layers": 4,
        "dropout": 0.1,
        "height": 25,
        "width": 29,
        "day_weight": 0.68,
        "night_weight": 0.22,
        "wind_weight": 3.8,
        "compensation_ratio": 0.48,
    }

    print(f"📋 Mamba模型配置:")
    for key, value in BEST_PARAMS.items():
        print(f"  {key}: {value}")

    # 创建模型实例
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

    # 加载模型权重
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print(f"✅ 模型加载成功!")
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  d_model: {BEST_PARAMS['d_model']}")
    print(f"  n_layers: {BEST_PARAMS['n_layers']}")
    print(f"  Lightning Mamba架构")

    # 初始化误差补偿器
    error_compensator = MAERadiationErrorCompensator(
        rad_indices=RAD_INDICES,
        compensation_ratio=BEST_PARAMS["compensation_ratio"],
    )

    # 加载测试数据集
    test_dataset = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_test.npy",
        "./preprocessed_v5_sliding/Y_test.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,  # 推理时可以用更大的batch size
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

    print(f"\n🔮 开始Ultra-Fast-Mamba推理...")
    print(f"  测试样本数: {len(test_dataset):,}")
    print(f"  批次数: {len(test_loader):,}")

    # 存储预测结果
    all_predictions = []
    all_targets = []
    all_masks = []
    all_indices = []

    inference_start_time = time.time()

    with torch.no_grad():
        for model_input, targets, masks, indices in tqdm(test_loader, desc="预测中"):
            model_input = model_input.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            # 模型预测
            raw_predictions = model(model_input)

            # 调整维度（如果需要）
            if len(raw_predictions.shape) > 4:
                raw_predictions = raw_predictions.reshape(
                    raw_predictions.size(0), -1, raw_predictions.size(-2), raw_predictions.size(-1)
                )

            # ========== 控制处理流程 ==========
            if USE_PHYSICS:
                raw_predictions = apply_physics_constraints(raw_predictions, masks, RAD_INDICES)

            if USE_COMPENSATOR:
                raw_predictions = error_compensator.apply_compensation(raw_predictions, masks)

            final_predictions = raw_predictions  # <- 全部对比模型统一为 raw + 条件处理

            # 存储结果
            all_predictions.append(final_predictions.cpu())
            all_targets.append(targets.cpu())
            all_masks.append(masks.cpu())
            all_indices.extend(indices.numpy())

    # 合并所有结果
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_masks = torch.cat(all_masks, dim=0)

    inference_time = time.time() - inference_start_time

    print(f"✅ 推理完成!")
    print(f"  推理时间: {inference_time:.2f} 秒")
    print(f"  最终预测形状: {all_predictions.shape}")
    print(f"  平均推理速度: {len(test_dataset) / inference_time:.1f} 样本/秒")

    # 🔴 关键：计算评估指标（含反标准化）
    print(f"\n📊 计算评估指标（含反标准化）...")
    metrics_results, predictions_denorm, targets_denorm = calculate_comprehensive_metrics_with_denorm(
        all_predictions, all_targets, all_masks, test_dataset, RAD_INDICES
    )

    # 创建DataFrame并保存为CSV
    df_metrics = pd.DataFrame(metrics_results)

    # 添加模型信息
    df_metrics['Model'] = 'Ultra-Fast-Mamba'
    df_metrics['Model_Config'] = f"d_model_{BEST_PARAMS['d_model']}_layers_{BEST_PARAMS['n_layers']}"
    df_metrics['Training_Epochs'] = 60  # 从训练脚本获取
    df_metrics['Best_Val_Loss'] = 'Unknown'  # 需要从历史文件获取
    df_metrics['Inference_Time_Sec'] = inference_time
    df_metrics['Total_Samples'] = len(test_dataset)
    df_metrics['Timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 添加Mamba特有信息
    df_metrics['D_Model'] = BEST_PARAMS['d_model']
    df_metrics['N_Layers'] = BEST_PARAMS['n_layers']
    df_metrics['Dropout_Rate'] = BEST_PARAMS['dropout']
    df_metrics['Compensation_Ratio'] = BEST_PARAMS['compensation_ratio']

    # 重新排列列顺序
    column_order = [
        'Model', 'Variable', 'Channel_Index', 'Data_Type', 'N_Samples', 'Denormalized',
        'MAE', 'RMSE', 'R2_Score', 'Correlation', 'Bias', 'MAPE_Percent', 'Units',
        'Model_Config', 'D_Model', 'N_Layers', 'Dropout_Rate', 'Compensation_Ratio',
        'Training_Epochs', 'Best_Val_Loss', 'Inference_Time_Sec', 'Total_Samples', 'Timestamp'
    ]
    df_metrics = df_metrics[column_order]

    # 保存CSV文件
    csv_filename = f"ultra_fast_mamba_prediction_metrics_denorm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_metrics.to_csv(csv_filename, index=False, float_format='%.8f')

    print(f"\n📄 评估指标已保存: {csv_filename}")

    # 打印主要结果总结
    print(f"\n🏆 Ultra-Fast-Mamba预测性能总结 (含反标准化):")
    print("=" * 60)

    for _, row in df_metrics.iterrows():
        var_name = row['Variable']
        data_type = row['Data_Type']
        mae = row['MAE']
        rmse = row['RMSE']
        r2 = row['R2_Score']
        n_samples = row['N_Samples']
        units = row['Units']
        denormalized = row['Denormalized']

        if data_type != "no_valid_data" and data_type != "no_daytime_data":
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

    # 打印Mamba特性总结
    print(f"\n🎯 Ultra-Fast-Mamba特性总结:")
    print(f"  Lightning Spatial Encoder: 大幅降采样 25×29 → 6×7")
    print(f"  Lightning-Mamba 层数: {BEST_PARAMS['n_layers']}")
    print(f"  d_model 维度: {BEST_PARAMS['d_model']}")
    print(f"  Dropout率: {BEST_PARAMS['dropout']}")
    print(f"  时间聚合: 1×1 Conv")
    print(f"  参数效率: 仅 {sum(p.numel() for p in model.parameters()):,} 参数")

    print(f"\n🔄 反标准化信息:")
    print(f"  风速通道反标准化: 使用 non_rad_means/stds")
    print(f"  辐射通道反标准化: 使用 day_means/stds")
    print(f"  误差计算: 基于反标准化后的真实物理值")

    # 可选：保存预测结果
    save_predictions = input("\n💾 是否保存完整预测结果？(y/n): ").lower().strip()
    if save_predictions in ['y', 'yes']:
        print("📁 保存预测结果...")

        results_dir = "./prediction_results"
        os.makedirs(results_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # 保存标准化和反标准化的结果
        np.save(f"{results_dir}/ultra_fast_mamba_predictions_raw_{timestamp}.npy", all_predictions.numpy())
        np.save(f"{results_dir}/ultra_fast_mamba_targets_raw_{timestamp}.npy", all_targets.numpy())
        np.save(f"{results_dir}/ultra_fast_mamba_predictions_denorm_{timestamp}.npy", predictions_denorm)
        np.save(f"{results_dir}/ultra_fast_mamba_targets_denorm_{timestamp}.npy", targets_denorm)
        np.save(f"{results_dir}/ultra_fast_mamba_masks_{timestamp}.npy", all_masks.numpy())

        print(f"✅ 预测结果已保存到: {results_dir}/")
        print(f"  - ultra_fast_mamba_predictions_raw_{timestamp}.npy (标准化)")
        print(f"  - ultra_fast_mamba_targets_raw_{timestamp}.npy (标准化)")
        print(f"  - ultra_fast_mamba_predictions_denorm_{timestamp}.npy (反标准化)")
        print(f"  - ultra_fast_mamba_targets_denorm_{timestamp}.npy (反标准化)")
        print(f"  - ultra_fast_mamba_masks_{timestamp}.npy")

    return df_metrics, all_predictions, all_targets, all_masks, predictions_denorm, targets_denorm


# ----------------- 主执行入口 -----------------
if __name__ == "__main__":
    print(f"🎯 Ultra-Fast-Mamba预测程序启动 (含反标准化)")
    print(f"设备: {DEVICE}")
    print(f"模型路径: {MODEL_PATH}")
    print(f"输出通道: {OUTPUT_CHANNELS}")
    print(f"辐射通道: {RAD_INDICES}")

    try:
        df_metrics, predictions, targets, masks, predictions_denorm, targets_denorm = predict_ultra_fast_mamba()

        print(f"\n🎉 Ultra-Fast-Mamba预测程序执行完成!")
        print(f"📈 主要性能指标 (反标准化后):")

        # 显示关键指标
        for var in ['U10', 'V10', 'SSRD', 'FDIR']:
            row = df_metrics[df_metrics['Variable'] == var]
            if not row.empty and row.iloc[0]['N_Samples'] > 0:
                mae = row.iloc[0]['MAE']
                rmse = row.iloc[0]['RMSE']
                r2 = row.iloc[0]['R2_Score']
                units = row.iloc[0]['Units']
                print(f"  {var} (反标准化): MAE={mae:.6f} {units}, RMSE={rmse:.6f} {units}, R²={r2:.6f}")

    except KeyboardInterrupt:
        print("\n⚠️ 预测被用户中断")

    except Exception as e:
        print(f"\n❌ 预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

    print(f"\n👋 程序结束")
