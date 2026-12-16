import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# 导入无物理约束的NODE-SA-ConvLSTM模型定义
from model.NODE_SA_ConvLSTM_No_physics import NODESAConvLSTMNoPhysics

# 设备配置
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda")

# 🔴 无物理约束模型路径
MODEL_PATH = "./node_sa_convlstm_no_physics_model_final.pth"

# 固定参数（与训练保持一致）
INPUT_CHANNELS = 8
OUTPUT_CHANNELS = 4
SEQ_LEN = 6
RAD_INDICES = [2, 3]  # ssrd, fdir


# =================== 滑动窗口数据集 ===================
class SlidingWindowDataset(Dataset):
    def __init__(self, X_path, Y_path, scaler_path, mask_path):
        """滑动窗口数据集"""
        print(f"加载滑动窗口数据...")

        # 加载预处理的滑动窗口数据
        self.X = np.load(X_path).astype(np.float32)
        self.Y = np.load(Y_path).astype(np.float32)
        self.masks = np.load(mask_path).astype(np.float32)

        # 处理掩码维度匹配
        if len(self.masks.shape) == 3 and len(self.masks) != len(self.Y):
            if len(self.masks) >= len(self.Y):
                self.masks = self.masks[:len(self.Y)]
            else:
                last_mask = self.masks[-1:]
                repeat_count = len(self.Y) - len(self.masks)
                self.masks = np.concatenate([self.masks, np.tile(last_mask, (repeat_count, 1, 1))], axis=0)

        # 标准化参数加载
        scaler_params = np.load(scaler_path, allow_pickle=True)
        self.main_params = scaler_params['main_params'].item()
        self.aux_params = scaler_params['aux_params'].item()

        # 提取具体的标准化参数
        self.rad_indices = self.main_params['rad_indices']
        self.non_rad_indices = self.main_params['non_rad_indices']

        print(f"预测数据集加载完成:")
        print(f"  X形状: {self.X.shape}")
        print(f"  Y形状: {self.Y.shape}")
        print(f"  Masks形状: {self.masks.shape}")
        print(f"  样本数量: {len(self.X)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # [6, 25, 29, 8]
        y = self.Y[idx]  # [25, 29, 4]
        mask = self.masks[idx]  # [25, 29]

        # 转换为模型需要的格式
        x_transposed = np.transpose(x, (3, 0, 1, 2))  # [8, 6, 25, 29]
        y_transposed = np.transpose(y, (2, 0, 1))  # [4, 25, 29]

        return (
            torch.FloatTensor(x_transposed),
            torch.FloatTensor(y_transposed),
            torch.FloatTensor(mask)
        )


# =================== MAE辐射误差补偿器 ===================
class MAERadiationErrorCompensator:
    """MAE辐射误差补偿器（适配无物理约束版本）"""

    def __init__(self, compensation_info=None):
        """从训练保存的信息初始化补偿器"""
        if compensation_info:
            self.compensation_stages = compensation_info.get('compensation_stages', [])
            self.current_stage = compensation_info.get('current_stage', 0)
            self.stability_threshold = compensation_info.get('stability_threshold', 5)
            self.compensation_ratio = compensation_info.get('compensation_ratio', 0.5)
            self.rad_indices = [2, 3]  # 固定为ssrd, fdir

            print(f"从训练状态恢复误差补偿器 (无物理约束版本):")
            print(f"  补偿阶段数: {self.current_stage}")
            if self.current_stage > 0:
                total_compensations = {}
                for idx in self.rad_indices:
                    total_compensations[idx] = sum(stage.get(idx, 0) for stage in self.compensation_stages)
                    channel_name = "ssrd" if idx == 2 else "fdir"
                    print(f"  {channel_name} - 累积补偿: {total_compensations[idx]:.6f}")
        else:
            # 默认初始化（无补偿）
            self.compensation_stages = []
            self.current_stage = 0
            self.rad_indices = [2, 3]
            print("初始化无补偿状态的误差补偿器 (无物理约束版本)")

    def apply_compensation(self, pred, mask):
        """应用训练时学习到的补偿"""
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


# =================== 🔴 无物理约束函数 ===================
def apply_no_physics_constraints(pred, mask, rad_indices=[2, 3]):
    """
    消融实验：无物理约束
    完全不修改预测结果，允许任意输出包括负值
    """
    if len(pred.shape) > 4:
        B = pred.size(0)
        pred = pred.reshape(B, -1, pred.size(-2), pred.size(-1))

    # 🔴 关键：完全不施加任何约束，直接返回原始预测
    # 允许辐射通道出现负值
    # 允许夜间区域非零
    # 完全依赖数据驱动
    return pred


# =================== 反标准化函数 ===================
def inverse_normalize_predictions(pred_tensor, target_tensor, mask_tensor, main_params, aux_params):
    """将标准化的预测结果反标准化为原始单位"""

    # 转换为numpy数组
    pred_np = pred_tensor.cpu().numpy()  # [B, C, H, W]
    target_np = target_tensor.cpu().numpy()
    mask_np = mask_tensor.cpu().numpy()  # [B, H, W]

    # 转换维度顺序 [B, C, H, W] -> [B, H, W, C]
    pred_np = np.transpose(pred_np, (0, 2, 3, 1))
    target_np = np.transpose(target_np, (0, 2, 3, 1))

    B, H, W, C = pred_np.shape

    print(f"反标准化处理 (无物理约束版本):")
    print(f"  数据形状: {pred_np.shape}")
    print(f"  标准化参数结构检查...")
    print(f"  可用参数键: {list(main_params.keys())}")

    try:
        # 获取实际的标准化参数
        rad_indices = main_params['rad_indices']  # [2, 3]
        non_rad_indices = main_params['non_rad_indices']  # [0, 1]

        # 使用实际的参数键名
        day_means = main_params['day_means']  # 辐射通道的白天均值
        day_stds = main_params['day_stds']  # 辐射通道的白天标准差
        non_rad_means = main_params['non_rad_means']  # 风速通道均值
        non_rad_stds = main_params['non_rad_stds']  # 风速通道标准差

        print(f"  找到标准化参数:")
        print(f"    day_means (全部): {day_means}")
        print(f"    day_stds (全部): {day_stds}")
        print(f"    non_rad_means: {non_rad_means}")
        print(f"    non_rad_stds: {non_rad_stds}")
        print(f"    rad_indices: {rad_indices}")
        print(f"    non_rad_indices: {non_rad_indices}")

        # 初始化反标准化结果
        pred_denorm = np.zeros_like(pred_np)
        target_denorm = np.zeros_like(target_np)

        # 反标准化辐射通道 (ssrd, fdir)
        for channel_idx in rad_indices:
            mean_val = day_means[channel_idx]
            std_val = day_stds[channel_idx]

            print(f"    辐射通道 {channel_idx}: mean={mean_val:.6f}, std={std_val:.6f}")

            pred_denorm[:, :, :, channel_idx] = pred_np[:, :, :, channel_idx] * std_val + mean_val
            target_denorm[:, :, :, channel_idx] = target_np[:, :, :, channel_idx] * std_val + mean_val

        # 反标准化风速通道 (u10, v10)
        for channel_idx in non_rad_indices:
            mean_val = non_rad_means[channel_idx]
            std_val = non_rad_stds[channel_idx]

            print(f"    风速通道 {channel_idx}: mean={mean_val:.6f}, std={std_val:.6f}")

            pred_denorm[:, :, :, channel_idx] = pred_np[:, :, :, channel_idx] * std_val + mean_val
            target_denorm[:, :, :, channel_idx] = target_np[:, :, :, channel_idx] * std_val + mean_val

        # 🔴 关键：无物理约束版本不进行任何后处理
        # 不确保辐射值非负
        # 不设置夜间为0
        # 保持预测的原始状态

        print(f"\n  反标准化成功 (保持无物理约束):")
        print(f"    预测范围: [{pred_denorm.min():.3f}, {pred_denorm.max():.3f}]")
        print(f"    真实范围: [{target_denorm.min():.3f}, {target_denorm.max():.3f}]")

        # 输出各通道的范围检查
        channel_names = ['u10', 'v10', 'ssrd', 'fdir']
        for i, name in enumerate(channel_names):
            pred_range = f"[{pred_denorm[:, :, :, i].min():.3f}, {pred_denorm[:, :, :, i].max():.3f}]"
            target_range = f"[{target_denorm[:, :, :, i].min():.3f}, {target_denorm[:, :, :, i].max():.3f}]"
            print(f"    {name}: 预测{pred_range}, 真实{target_range}")

            # 🔴 特别检查辐射通道的负值情况
            if i in [2, 3]:  # 辐射通道
                # 检查所有区域的负值（包括夜间）
                all_pred = pred_denorm[:, :, :, i].flatten()
                all_target = target_denorm[:, :, :, i].flatten()

                pred_negative = (all_pred < 0).sum()
                target_negative = (all_target < 0).sum()
                total_pixels = len(all_pred)

                print(
                    f"    {name} 负值统计: 预测{pred_negative}/{total_pixels} ({100 * pred_negative / total_pixels:.1f}%), 真实{target_negative}/{total_pixels} ({100 * target_negative / total_pixels:.1f}%)")

                # 白天区域的统计
                day_count = 0
                day_pred_negative = 0
                day_target_negative = 0
                for b in range(B):
                    day_mask = mask_np[b] > 0
                    if day_mask.sum() > 0:
                        day_count += day_mask.sum()
                        day_pred_negative += (pred_denorm[b, day_mask, i] < 0).sum()
                        day_target_negative += (target_denorm[b, day_mask, i] < 0).sum()

                if day_count > 0:
                    print(
                        f"    {name} 白天负值: 预测{day_pred_negative}/{day_count} ({100 * day_pred_negative / day_count:.1f}%), 真实{day_target_negative}/{day_count} ({100 * day_target_negative / day_count:.1f}%)")

        return pred_denorm, target_denorm, mask_np

    except KeyError as e:
        print(f"  ❌ 缺少标准化参数: {e}")
        print(f"  可用参数键: {list(main_params.keys())}")
        raise ValueError(f"标准化参数结构不匹配: {e}")

    except Exception as e:
        print(f"  ❌ 反标准化失败: {e}")
        raise


# =================== 评估指标计算 ===================
def calculate_comprehensive_metrics(pred_denorm, target_denorm, mask_np):
    """计算全面的评估指标（适配无物理约束版本）"""

    channel_names = ['u10', 'v10', 'ssrd', 'fdir']
    rad_indices = [2, 3]

    metrics = {}

    print(f"\n📊 计算各通道评估指标 (无物理约束版本):")

    for c, name in enumerate(channel_names):
        print(f"\n处理 {name} 通道...")
        channel_metrics = {}

        if c in rad_indices:
            # 辐射通道：分别计算全域和白天区域指标

            # 🔴 全域指标（包括夜间，体现无物理约束的特点）
            pred_all = pred_denorm[:, :, :, c].flatten()
            target_all = target_denorm[:, :, :, c].flatten()

            # 移除异常值但保留负值
            valid_mask = np.isfinite(pred_all) & np.isfinite(target_all)
            pred_all_valid = pred_all[valid_mask]
            target_all_valid = target_all[valid_mask]

            if len(pred_all_valid) > 0:
                channel_metrics['RMSE_All'] = np.sqrt(mean_squared_error(target_all_valid, pred_all_valid))
                channel_metrics['MAE_All'] = mean_absolute_error(target_all_valid, pred_all_valid)
                channel_metrics['R2_All'] = r2_score(target_all_valid, pred_all_valid)
                channel_metrics['Bias_All'] = np.mean(pred_all_valid - target_all_valid)
                channel_metrics['Correlation_All'] = np.corrcoef(pred_all_valid, target_all_valid)[0, 1] if len(
                    pred_all_valid) > 1 else 0

                # 负值比例
                pred_negative_ratio = (pred_all_valid < 0).sum() / len(pred_all_valid) * 100
                target_negative_ratio = (target_all_valid < 0).sum() / len(target_all_valid) * 100
                channel_metrics['Pred_Negative_Ratio_All'] = pred_negative_ratio
                channel_metrics['Target_Negative_Ratio_All'] = target_negative_ratio

            # 白天区域指标
            all_pred = []
            all_target = []

            for b in range(pred_denorm.shape[0]):
                day_mask = mask_np[b] > 0
                if np.any(day_mask):
                    day_pred = pred_denorm[b, day_mask, c]
                    day_target = target_denorm[b, day_mask, c]
                    all_pred.extend(day_pred)
                    all_target.extend(day_target)

            if len(all_pred) > 0:
                all_pred = np.array(all_pred)
                all_target = np.array(all_target)

                # 基础指标
                channel_metrics['RMSE'] = np.sqrt(mean_squared_error(all_target, all_pred))
                channel_metrics['MAE'] = mean_absolute_error(all_target, all_pred)
                channel_metrics['R2'] = r2_score(all_target, all_pred)
                channel_metrics['Bias'] = np.mean(all_pred - all_target)
                channel_metrics['Correlation'] = np.corrcoef(all_pred, all_target)[0, 1] if len(all_pred) > 1 else 0
                channel_metrics['StdDev_Ratio'] = np.std(all_pred) / (np.std(all_target) + 1e-8)

                # 相对误差
                mean_target = np.mean(all_target)
                if mean_target > 0:
                    channel_metrics['MAPE'] = np.mean(
                        np.abs((all_target - all_pred) / np.maximum(all_target, 0.1))) * 100
                    channel_metrics['Relative_RMSE'] = (channel_metrics['RMSE'] / mean_target) * 100

                # 🔴 特殊指标：负值比例
                pred_negative_ratio = (all_pred < 0).sum() / len(all_pred) * 100
                target_negative_ratio = (all_target < 0).sum() / len(all_target) * 100
                channel_metrics['Pred_Negative_Ratio'] = pred_negative_ratio
                channel_metrics['Target_Negative_Ratio'] = target_negative_ratio

                channel_metrics['Sample_Count'] = len(all_pred)
                channel_metrics['Region'] = 'Day'

                print(
                    f"  白天区域 - RMSE: {channel_metrics['RMSE']:.4f}, MAE: {channel_metrics['MAE']:.4f}, R²: {channel_metrics['R2']:.4f}")
                print(f"  白天负值比例 - 预测: {pred_negative_ratio:.1f}%, 真实: {target_negative_ratio:.1f}%")

                if len(pred_all_valid) > 0:
                    print(
                        f"  全域 - RMSE: {channel_metrics['RMSE_All']:.4f}, MAE: {channel_metrics['MAE_All']:.4f}, R²: {channel_metrics['R2_All']:.4f}")

        else:
            # 风速通道：全区域计算
            pred_flat = pred_denorm[:, :, :, c].flatten()
            target_flat = target_denorm[:, :, :, c].flatten()

            # 移除异常值
            valid_mask = np.isfinite(pred_flat) & np.isfinite(target_flat)
            pred_valid = pred_flat[valid_mask]
            target_valid = target_flat[valid_mask]

            if len(pred_valid) > 0:
                # 基础指标
                channel_metrics['RMSE'] = np.sqrt(mean_squared_error(target_valid, pred_valid))
                channel_metrics['MAE'] = mean_absolute_error(target_valid, pred_valid)
                channel_metrics['R2'] = r2_score(target_valid, pred_valid)
                channel_metrics['Bias'] = np.mean(pred_valid - target_valid)
                channel_metrics['Correlation'] = np.corrcoef(pred_valid, target_valid)[0, 1] if len(
                    pred_valid) > 1 else 0
                channel_metrics['StdDev_Ratio'] = np.std(pred_valid) / (np.std(target_valid) + 1e-8)

                # 相对误差
                mean_target = np.mean(np.abs(target_valid))
                if mean_target > 0:
                    channel_metrics['MAPE'] = np.mean(
                        np.abs((target_valid - pred_valid) / np.maximum(np.abs(target_valid), 0.1))) * 100
                    channel_metrics['Relative_RMSE'] = (channel_metrics['RMSE'] / mean_target) * 100

                channel_metrics['Sample_Count'] = len(pred_valid)
                channel_metrics['Region'] = 'Overall'

                print(
                    f"  全域 - RMSE: {channel_metrics['RMSE']:.4f}, MAE: {channel_metrics['MAE']:.4f}, R²: {channel_metrics['R2']:.4f}")

        metrics[name] = channel_metrics

    return metrics


# =================== 可视化函数 ===================
def visualize_predictions(pred_denorm, target_denorm, mask_np, save_dir="./node_sa_convlstm_no_physics_results"):
    """可视化预测结果（适配无物理约束版本）"""

    os.makedirs(save_dir, exist_ok=True)
    channel_names = ['u10', 'v10', 'ssrd', 'fdir']
    units = ['m/s', 'm/s', 'J/m²', 'J/m²']

    # 选择几个代表性样本
    n_samples = min(3, pred_denorm.shape[0])
    sample_indices = np.linspace(0, pred_denorm.shape[0] - 1, n_samples, dtype=int)

    for idx in sample_indices:
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        fig.suptitle(f'NODE-SA-ConvLSTM (无物理约束) 预测结果 - 样本 {idx + 1}', fontsize=16, fontweight='bold')

        for c, (name, unit) in enumerate(zip(channel_names, units)):
            pred_sample = pred_denorm[idx, :, :, c]
            target_sample = target_denorm[idx, :, :, c]
            mask_sample = mask_np[idx]

            # 🔴 修改：无物理约束版本的显示范围计算
            if c in [2, 3]:  # 辐射通道
                # 包含所有区域，不仅仅是白天
                vmin = min(np.min(pred_sample), np.min(target_sample))
                vmax = max(np.max(pred_sample), np.max(target_sample))

                # 如果存在负值，确保显示范围包含负值
                if vmin < 0:
                    vmin = vmin * 1.1  # 稍微扩展负值范围
                if vmax < 1:
                    vmax = 1
            else:  # 风速通道
                vmin = min(np.min(pred_sample), np.min(target_sample))
                vmax = max(np.max(pred_sample), np.max(target_sample))

            # 预测值
            im1 = axes[0, c].imshow(pred_sample, cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
            axes[0, c].set_title(f'预测 {name}')
            axes[0, c].set_xticks([])
            axes[0, c].set_yticks([])
            plt.colorbar(im1, ax=axes[0, c], label=unit, shrink=0.8)

            # 真实值
            im2 = axes[1, c].imshow(target_sample, cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
            axes[1, c].set_title(f'真实 {name}')
            axes[1, c].set_xticks([])
            axes[1, c].set_yticks([])
            plt.colorbar(im2, ax=axes[1, c], label=unit, shrink=0.8)

            # 误差
            error = pred_sample - target_sample

            # 🔴 修改：无物理约束版本显示全域误差
            if c in [2, 3]:  # 辐射通道
                # 不仅显示白天误差，而是全域误差
                # 但可以用掩码来标识白天/夜间区域的差异
                pass  # 保持error不变，显示全域

            # 处理误差显示范围
            error_finite = error[np.isfinite(error)]
            if len(error_finite) > 0:
                error_max = max(abs(np.min(error_finite)), abs(np.max(error_finite)))
                if error_max > 0:
                    im3 = axes[2, c].imshow(error, cmap='RdBu', vmin=-error_max, vmax=error_max)
                else:
                    im3 = axes[2, c].imshow(error, cmap='RdBu')
            else:
                im3 = axes[2, c].imshow(error, cmap='RdBu')

            axes[2, c].set_title(f'误差 {name}')
            axes[2, c].set_xticks([])
            axes[2, c].set_yticks([])
            plt.colorbar(im3, ax=axes[2, c], label=unit, shrink=0.8)

            # 🔴 添加：为辐射通道添加日夜掩码轮廓
            if c in [2, 3]:
                for row in range(3):
                    axes[row, c].contour(mask_sample, levels=[0.5], colors='white', linewidths=1, alpha=0.7)

        plt.tight_layout()
        plt.savefig(f'{save_dir}/prediction_sample_{idx + 1}.png', dpi=300, bbox_inches='tight')
        plt.close()

    print(f"可视化结果已保存到: {save_dir}")


def plot_scatter_comparison(pred_denorm, target_denorm, mask_np, save_dir="./node_sa_convlstm_no_physics_results"):
    """绘制散点图对比（适配无物理约束版本）"""

    channel_names = ['u10', 'v10', 'ssrd', 'fdir']
    units = ['m/s', 'm/s', 'J/m²', 'J/m²']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    plt.suptitle('NODE-SA-ConvLSTM (无物理约束) 预测 vs 真实值散点图', fontsize=16, fontweight='bold')

    for c, (name, unit) in enumerate(zip(channel_names, units)):
        if c in [2, 3]:  # 辐射通道
            # 🔴 修改：显示白天区域，但标注负值情况
            all_pred = []
            all_target = []

            for b in range(pred_denorm.shape[0]):
                day_mask = mask_np[b] > 0
                if np.any(day_mask):
                    day_pred = pred_denorm[b, day_mask, c]
                    day_target = target_denorm[b, day_mask, c]
                    all_pred.extend(day_pred)
                    all_target.extend(day_target)

            if len(all_pred) > 0:
                all_pred = np.array(all_pred)
                all_target = np.array(all_target)

                # 采样以避免点太多
                n_points = min(5000, len(all_pred))
                indices = np.random.choice(len(all_pred), n_points, replace=False)
                sample_pred = all_pred[indices]
                sample_target = all_target[indices]

                # 🔴 特殊处理：用颜色区分正负值
                positive_mask = (sample_pred >= 0) & (sample_target >= 0)
                negative_pred_mask = (sample_pred < 0) & (sample_target >= 0)
                negative_target_mask = (sample_pred >= 0) & (sample_target < 0)
                both_negative_mask = (sample_pred < 0) & (sample_target < 0)

                # 绘制不同类型的点
                if positive_mask.sum() > 0:
                    axes[c].scatter(sample_target[positive_mask], sample_pred[positive_mask],
                                    alpha=0.5, s=1, c='blue', label='正常值')
                if negative_pred_mask.sum() > 0:
                    axes[c].scatter(sample_target[negative_pred_mask], sample_pred[negative_pred_mask],
                                    alpha=0.7, s=2, c='red', label='预测负值')
                if negative_target_mask.sum() > 0:
                    axes[c].scatter(sample_target[negative_target_mask], sample_pred[negative_target_mask],
                                    alpha=0.7, s=2, c='orange', label='真实负值')
                if both_negative_mask.sum() > 0:
                    axes[c].scatter(sample_target[both_negative_mask], sample_pred[both_negative_mask],
                                    alpha=0.7, s=2, c='purple', label='双负值')

                # 计算R²
                r2 = r2_score(all_target, all_pred)

                # 绘制完美预测线
                min_val = min(np.min(sample_target), np.min(sample_pred))
                max_val = max(np.max(sample_target), np.max(sample_pred))
                if max_val > min_val:
                    axes[c].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8,
                                 label=f'完美预测 (R²={r2:.3f})')

                # 🔴 添加：统计负值比例
                pred_neg_ratio = (all_pred < 0).sum() / len(all_pred) * 100
                target_neg_ratio = (all_target < 0).sum() / len(all_target) * 100

                axes[c].set_xlabel(f'真实 {name} ({unit})')
                axes[c].set_ylabel(f'预测 {name} ({unit})')
                axes[c].set_title(
                    f'{name} - 白天区域\n预测负值: {pred_neg_ratio:.1f}%, 真实负值: {target_neg_ratio:.1f}%')
                axes[c].legend(fontsize=8)
                axes[c].grid(True, alpha=0.3)

        else:  # 风速通道
            pred_flat = pred_denorm[:, :, :, c].flatten()
            target_flat = target_denorm[:, :, :, c].flatten()

            # 移除异常值
            valid_mask = np.isfinite(pred_flat) & np.isfinite(target_flat)
            pred_valid = pred_flat[valid_mask]
            target_valid = target_flat[valid_mask]

            if len(pred_valid) > 0:
                # 采样
                n_points = min(5000, len(pred_valid))
                indices = np.random.choice(len(pred_valid), n_points, replace=False)
                sample_pred = pred_valid[indices]
                sample_target = target_valid[indices]

                axes[c].scatter(sample_target, sample_pred, alpha=0.5, s=1)

                # 计算R²
                r2 = r2_score(target_valid, pred_valid)

                # 绘制完美预测线
                min_val = min(np.min(sample_target), np.min(sample_pred))
                max_val = max(np.max(sample_target), np.max(sample_pred))
                axes[c].plot([min_val, max_val], [min_val, max_val], 'r--', label=f'完美预测 (R²={r2:.3f})')

                axes[c].set_xlabel(f'真实 {name} ({unit})')
                axes[c].set_ylabel(f'预测 {name} ({unit})')
                axes[c].set_title(f'{name} - 全域')
                axes[c].legend()
                axes[c].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/scatter_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"散点图对比已保存到: {save_dir}/scatter_comparison.png")


# =================== 主预测函数 ===================
def predict_node_sa_convlstm_no_physics():
    """NODE-SA-ConvLSTM (无物理约束) 模型预测"""

    print("🔮 开始NODE-SA-ConvLSTM (无物理约束) 模型预测")
    print("=" * 60)

    # 寻找模型文件
    model_candidates = [
        MODEL_PATH,
        "./node_sa_convlstm_no_physics_model_final_epoch_80.pth",
        "./node_sa_convlstm_no_physics_model_final_epoch_70.pth"
    ]

    actual_model_path = None
    for candidate in model_candidates:
        if os.path.exists(candidate):
            actual_model_path = candidate
            break

    if actual_model_path is None:
        # 搜索所有可能的checkpoint文件
        checkpoint_files = [f for f in os.listdir('.') if
                            f.startswith('node_sa_convlstm_no_physics_model_final_epoch_') and f.endswith('.pth')]
        if checkpoint_files:
            # 找到最新的checkpoint
            latest_epoch = max([int(f.split('_epoch_')[1].split('.pth')[0]) for f in checkpoint_files])
            actual_model_path = f"./node_sa_convlstm_no_physics_model_final_epoch_{latest_epoch}.pth"
            print(f"🔍 自动找到最新checkpoint: {actual_model_path}")
        else:
            raise FileNotFoundError(f"找不到任何NODE-SA-ConvLSTM (无物理约束) 模型文件！")

    # 加载模型检查点
    print(f"📁 加载模型: {actual_model_path}")
    checkpoint = torch.load(actual_model_path, map_location=DEVICE, weights_only=False)

    # 获取模型配置
    model_config = checkpoint['model_config']
    error_compensator_info = checkpoint.get('error_compensator', None)

    print(f"✅ 模型配置:")
    print(f"  输入通道: {model_config['input_channels']}")
    print(f"  隐藏维度: {model_config['hidden_dim']}")
    print(f"  输出通道: {model_config['output_channels']}")
    print(f"  序列长度: {model_config['seq_len']}")
    print(f"  ODE积分时间: {model_config['ode_time']}")
    print(f"  层数: {model_config['num_layers']}")
    print(f"  注意力头数: {model_config['num_heads']}")
    print(f"  🔴 物理约束: {model_config.get('physics_constraints', 'Unknown')}")

    # 🔴 初始化无物理约束的NODE-SA-ConvLSTM模型
    model = NODESAConvLSTMNoPhysics(
        input_channels=model_config['input_channels'],
        hidden_dim=model_config['hidden_dim'],
        output_channels=model_config['output_channels'],
        seq_len=model_config['seq_len'],
        ode_time=model_config['ode_time'],
        num_layers=model_config['num_layers'],
        num_heads=model_config['num_heads'],
        dropout=model_config['dropout']
    ).to(DEVICE)

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✅ 模型加载成功!")
    print(f"  训练轮数: {checkpoint['epoch']}")
    print(f"  最终验证损失: {checkpoint['val_loss']:.6f}")
    print(f"  最佳验证损失: {checkpoint['best_val_loss']:.6f} (Epoch {checkpoint['best_epoch']})")

    # 初始化误差补偿器
    error_compensator = MAERadiationErrorCompensator(error_compensator_info)

    # 加载测试数据集
    test_set = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_test.npy",
        "./preprocessed_v5_sliding/Y_test.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy"
    )

    test_loader = DataLoader(
        test_set,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"\n🔍 开始预测...")

    # 存储所有预测结果
    all_predictions = []
    all_targets = []
    all_masks = []

    prediction_start_time = time.time()

    with torch.no_grad():
        for batch_idx, (model_input, target, mask) in enumerate(test_loader):
            model_input = model_input.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            # 模型预测
            raw_pred = model(model_input)

            # 调整维度
            if len(raw_pred.shape) > 4:
                raw_pred = raw_pred.reshape(raw_pred.size(0), -1, raw_pred.size(-2), raw_pred.size(-1))

            # 🔴 关键：不应用物理约束
            pred = apply_no_physics_constraints(raw_pred, mask, RAD_INDICES)

            # 应用误差补偿
            compensated_pred = error_compensator.apply_compensation(pred, mask)

            # 收集结果
            all_predictions.append(compensated_pred.cpu())
            all_targets.append(target.cpu())
            all_masks.append(mask.cpu())

            if (batch_idx + 1) % 10 == 0:
                print(f"  已处理 {batch_idx + 1}/{len(test_loader)} 批次")

    prediction_time = time.time() - prediction_start_time

    # 合并所有批次结果
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_masks = torch.cat(all_masks, dim=0)

    print(f"✅ 预测完成!")
    print(f"  预测时间: {prediction_time:.2f}秒")
    print(f"  总样本数: {len(all_predictions)}")
    print(f"  预测形状: {all_predictions.shape}")

    # 🔴 检查无物理约束的预测特征
    print(f"\n🔍 无物理约束预测特征检查:")
    rad_predictions = all_predictions[:, RAD_INDICES]
    rad_targets = all_targets[:, RAD_INDICES]

    pred_negative_count = (rad_predictions < 0).sum().item()
    pred_total_count = rad_predictions.numel()
    target_negative_count = (rad_targets < 0).sum().item()

    print(
        f"  辐射通道预测负值: {pred_negative_count}/{pred_total_count} ({100 * pred_negative_count / pred_total_count:.1f}%)")
    print(
        f"  辐射通道真实负值: {target_negative_count}/{pred_total_count} ({100 * target_negative_count / pred_total_count:.1f}%)")
    print(f"  预测值范围: [{rad_predictions.min():.3f}, {rad_predictions.max():.3f}]")
    print(f"  真实值范围: [{rad_targets.min():.3f}, {rad_targets.max():.3f}]")

    # 反标准化
    print(f"\n📊 反标准化预测结果...")
    pred_denorm, target_denorm, mask_np = inverse_normalize_predictions(
        all_predictions, all_targets, all_masks,
        test_set.main_params, test_set.aux_params
    )

    # 计算评估指标
    print(f"\n📈 计算评估指标...")
    metrics = calculate_comprehensive_metrics(pred_denorm, target_denorm, mask_np)

    # 创建结果保存目录
    result_dir = "./node_sa_convlstm_no_physics_results"
    os.makedirs(result_dir, exist_ok=True)

    # 保存详细指标报告
    print(f"\n📋 生成详细评估报告...")
    with open(f"{result_dir}/evaluation_report.txt", "w", encoding='utf-8') as f:
        f.write("NODE-SA-ConvLSTM (无物理约束) 模型预测评估报告\n")
        f.write("=" * 60 + "\n")
        f.write(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"模型路径: {actual_model_path}\n")
        f.write(f"总样本数: {len(all_predictions)}\n")
        f.write(f"预测用时: {prediction_time:.2f}秒\n")
        f.write(f"物理约束: 已完全移除\n\n")

        # 🔴 添加无物理约束的特殊统计
        f.write("无物理约束特征统计:\n")
        f.write("-" * 30 + "\n")
        f.write(f"辐射通道预测负值比例: {100 * pred_negative_count / pred_total_count:.1f}%\n")
        f.write(f"辐射通道真实负值比例: {100 * target_negative_count / pred_total_count:.1f}%\n")
        f.write(f"预测值范围: [{rad_predictions.min():.3f}, {rad_predictions.max():.3f}]\n")
        f.write(f"真实值范围: [{rad_targets.min():.3f}, {rad_targets.max():.3f}]\n\n")

        for channel_name, channel_metrics in metrics.items():
            f.write(f"{channel_name.upper()} 通道评估结果:\n")
            f.write("-" * 30 + "\n")
            for metric_name, value in channel_metrics.items():
                if isinstance(value, float):
                    f.write(f"  {metric_name}: {value:.6f}\n")
                else:
                    f.write(f"  {metric_name}: {value}\n")
            f.write("\n")

        # 添加误差补偿信息
        if error_compensator.current_stage > 0:
            f.write("误差补偿信息:\n")
            f.write("-" * 30 + "\n")
            f.write(f"  补偿阶段数: {error_compensator.current_stage}\n")
            for idx in error_compensator.rad_indices:
                total_bias = sum(stage.get(idx, 0) for stage in error_compensator.compensation_stages)
                channel_name = "ssrd" if idx == 2 else "fdir"
                f.write(f"  {channel_name} - 累积补偿: {total_bias:.6f}\n")

    # 保存预测结果
    print(f"💾 保存预测结果...")
    np.savez_compressed(
        f"{result_dir}/node_sa_convlstm_no_physics_predictions.npz",
        predictions=pred_denorm,
        targets=target_denorm,
        masks=mask_np,
        metrics=metrics,
        model_info={
            'model_path': actual_model_path,
            'epoch': checkpoint['epoch'],
            'best_val_loss': checkpoint['best_val_loss'],
            'compensation_stages': error_compensator.current_stage,
            'physics_constraints': False,
            'pred_negative_count': pred_negative_count,
            'pred_total_count': pred_total_count
        }
    )

    # 生成可视化
    print(f"🎨 生成可视化结果...")
    visualize_predictions(pred_denorm, target_denorm, mask_np, result_dir)
    plot_scatter_comparison(pred_denorm, target_denorm, mask_np, result_dir)

    # 打印总结
    print(f"\n🎉 NODE-SA-ConvLSTM (无物理约束) 预测完成!")
    print("=" * 60)
    print(f"结果保存在: {result_dir}")
    print(f"\n📊 关键指标总结:")

    for channel_name, channel_metrics in metrics.items():
        if 'RMSE' in channel_metrics and 'R2' in channel_metrics:
            region = "白天" if channel_name in ['ssrd', 'fdir'] else "全域"
            rmse = channel_metrics['RMSE']
            r2 = channel_metrics['R2']
            print(f"  {channel_name} ({region}): RMSE={rmse:.4f}, R²={r2:.4f}")

            # 🔴 特别显示辐射通道的负值比例
            if channel_name in ['ssrd', 'fdir'] and 'Pred_Negative_Ratio' in channel_metrics:
                neg_ratio = channel_metrics['Pred_Negative_Ratio']
                print(f"    预测负值比例: {neg_ratio:.1f}%")

    print(f"\n🔴 无物理约束模型特点:")
    print(f"  ✅ 保留完整的NODE-SA-ConvLSTM架构")
    print(f"  ✅ 时间+空间双注意力机制")
    print(f"  ✅ ODE连续时间动力学")
    print(f"  ❌ 完全移除物理约束")
    print(f"  ⚠️ 辐射通道可能输出负值: {100 * pred_negative_count / pred_total_count:.1f}%")

    return pred_denorm, target_denorm, mask_np, metrics


# =================== 主执行入口 ===================
if __name__ == "__main__":
    print("🔮 NODE-SA-ConvLSTM (无物理约束) 模型预测程序")
    print(f"设备: {DEVICE}")

    try:
        # 开始预测
        predictions, targets, masks, metrics = predict_node_sa_convlstm_no_physics()

        print(f"\n🎯 预测程序执行完成!")

    except FileNotFoundError as e:
        print(f"\n❌ 文件未找到: {e}")
        print("请确保以下文件存在：")
        print("  - 训练好的模型文件 (node_sa_convlstm_no_physics_model_final*.pth)")
        print("  - 测试数据文件 (./preprocessed_v5_sliding/)")
        print("  - NODE-SA-ConvLSTM无物理约束模型定义文件 (model/NODE_SA_ConvLSTM_No_physics.py)")

    except Exception as e:
        print(f"\n❌ 预测过程中出现错误: {e}")
        import traceback

        traceback.print_exc()
