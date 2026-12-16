import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# 导入NODE-Only模型
from model.NODE_ConvLSTM_No_ConvLSTM import NODEOnlyModel

# 设备配置
DEVICE = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda")
MODEL_PATH = "./node_only_model_final.pth"
RESULTS_DIR = "./node_only_results"

# 确保结果目录存在
os.makedirs(RESULTS_DIR, exist_ok=True)


# =================== 滑动窗口数据集 ===================
class SlidingWindowDataset(Dataset):
    def __init__(self, X_path, Y_path, scaler_path, mask_path):
        print(f"加载预测数据...")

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

        # 🔧 修复：加载标准化参数并检查结构
        scaler_params = np.load(scaler_path, allow_pickle=True)
        print(f"标准化参数文件键名: {list(scaler_params.keys())}")

        self.main_params = scaler_params['main_params'].item()
        self.aux_params = scaler_params['aux_params'].item()

        # 打印main_params的结构
        print(f"main_params键名: {list(self.main_params.keys())}")
        print(f"aux_params键名: {list(self.aux_params.keys())}")

        self.rad_indices = self.main_params['rad_indices']
        self.non_rad_indices = self.main_params['non_rad_indices']

        print(f"预测数据加载完成:")
        print(f"  X形状: {self.X.shape}")
        print(f"  Y形状: {self.Y.shape}")
        print(f"  Masks形状: {self.masks.shape}")
        print(f"  样本数量: {len(self.X)}")
        print(f"  辐射通道索引: {self.rad_indices}")
        print(f"  非辐射通道索引: {self.non_rad_indices}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # [window_size, H, W, C]
        y = self.Y[idx]  # [H, W, C]
        mask = self.masks[idx]  # [H, W]

        # 转换维度
        x_transposed = np.transpose(x, (3, 0, 1, 2))  # [C, window_size, H, W]
        y_transposed = np.transpose(y, (2, 0, 1))  # [C, H, W]

        return (
            torch.FloatTensor(x_transposed),
            torch.FloatTensor(y_transposed),
            torch.FloatTensor(mask)
        )


# =================== MAE辐射误差补偿器 ===================
class MAERadiationErrorCompensator:
    def __init__(self, compensation_info=None):
        if compensation_info:
            self.compensation_stages = compensation_info.get("compensation_stages", [])
            self.current_stage = compensation_info.get("current_stage", 0)
            self.stability_threshold = compensation_info.get("stability_threshold", 5)
            self.compensation_ratio = compensation_info.get("compensation_ratio", 0.5)
            self.stable_counts = compensation_info.get("stable_counts", {})
        else:
            self.compensation_stages = []
            self.current_stage = 0
            self.stability_threshold = 5
            self.compensation_ratio = 0.5
            self.stable_counts = {}

        print(f"误差补偿器加载完成:")
        print(f"  补偿阶段数: {len(self.compensation_stages)}")
        print(f"  当前阶段: {self.current_stage}")

    def apply_compensation(self, pred, mask):
        if not self.compensation_stages:
            return pred

        compensated_pred = pred.clone()
        mask_expanded = mask.unsqueeze(1)
        rad_indices = [2, 3]  # ssrd, fdir

        for channel_idx in rad_indices:
            total_bias = sum(stage.get(channel_idx, 0) for stage in self.compensation_stages)

            if total_bias != 0:
                day_region = mask_expanded[:, 0:1]
                compensated_pred[:, [channel_idx]] = (
                        pred[:, [channel_idx]] - total_bias * day_region
                )

        return compensated_pred


# =================== 物理约束函数 ===================
def apply_physics_constraints(pred, mask, rad_indices=[2, 3]):
    """对预测结果应用物理约束"""
    if len(pred.shape) > 4:
        B = pred.size(0)
        pred = pred.reshape(B, -1, pred.size(-2), pred.size(-1))

    B, C, H, W = pred.shape
    result = pred.clone()
    mask_expanded = mask.unsqueeze(1)

    for c in rad_indices:
        day_region = mask_expanded[:, 0:1]
        night_value = -2.0  # 与预处理一致
        result[:, c:c + 1] = torch.where(day_region > 0, pred[:, c:c + 1], night_value)

    return result


# =================== 🔧 修复的反标准化函数 ===================
def denormalize_data(data, scaler_params, rad_indices, non_rad_indices):
    """修复版反标准化数据函数"""
    denormalized = np.zeros_like(data)

    print(f"反标准化参数检查:")
    print(f"  scaler_params键名: {list(scaler_params.keys())}")

    # 🔧 检查不同可能的键名结构
    # 可能的键名格式1: rad_means, rad_stds, non_rad_means, non_rad_stds
    # 可能的键名格式2: mean, std (统一格式)
    # 可能的键名格式3: means, stds (复数形式)

    # 处理辐射通道
    for i, rad_idx in enumerate(rad_indices):
        try:
            # 尝试不同的键名格式
            if 'rad_means' in scaler_params and 'rad_stds' in scaler_params:
                rad_mean = scaler_params['rad_means'][i]
                rad_std = scaler_params['rad_stds'][i]
            elif 'means' in scaler_params and 'stds' in scaler_params:
                rad_mean = scaler_params['means'][rad_idx]
                rad_std = scaler_params['stds'][rad_idx]
            elif 'mean' in scaler_params and 'std' in scaler_params:
                rad_mean = scaler_params['mean'][rad_idx]
                rad_std = scaler_params['std'][rad_idx]
            else:
                # 查看所有键名，尝试找到包含mean/std的键
                mean_keys = [k for k in scaler_params.keys() if 'mean' in k.lower()]
                std_keys = [k for k in scaler_params.keys() if 'std' in k.lower()]
                print(f"  找到的mean相关键: {mean_keys}")
                print(f"  找到的std相关键: {std_keys}")

                if mean_keys and std_keys:
                    rad_mean = scaler_params[mean_keys[0]][rad_idx]
                    rad_std = scaler_params[std_keys[0]][rad_idx]
                else:
                    print(f"  警告: 未找到辐射通道的标准化参数，跳过反标准化")
                    denormalized[..., rad_idx] = data[..., rad_idx]
                    continue

            denormalized[..., rad_idx] = data[..., rad_idx] * rad_std + rad_mean
            print(f"  辐射通道{rad_idx}: mean={rad_mean:.6f}, std={rad_std:.6f}")

        except (KeyError, IndexError) as e:
            print(f"  警告: 辐射通道{rad_idx}反标准化失败: {e}")
            denormalized[..., rad_idx] = data[..., rad_idx]

    # 处理非辐射通道
    for i, non_rad_idx in enumerate(non_rad_indices):
        try:
            # 尝试不同的键名格式
            if 'non_rad_means' in scaler_params and 'non_rad_stds' in scaler_params:
                non_rad_mean = scaler_params['non_rad_means'][i]
                non_rad_std = scaler_params['non_rad_stds'][i]
            elif 'means' in scaler_params and 'stds' in scaler_params:
                non_rad_mean = scaler_params['means'][non_rad_idx]
                non_rad_std = scaler_params['stds'][non_rad_idx]
            elif 'mean' in scaler_params and 'std' in scaler_params:
                non_rad_mean = scaler_params['mean'][non_rad_idx]
                non_rad_std = scaler_params['std'][non_rad_idx]
            else:
                # 查看所有键名
                mean_keys = [k for k in scaler_params.keys() if 'mean' in k.lower()]
                std_keys = [k for k in scaler_params.keys() if 'std' in k.lower()]

                if mean_keys and std_keys:
                    # 尝试第二个键（可能是非辐射的）
                    if len(mean_keys) > 1 and len(std_keys) > 1:
                        non_rad_mean = scaler_params[mean_keys[1]][non_rad_idx]
                        non_rad_std = scaler_params[std_keys[1]][non_rad_idx]
                    else:
                        non_rad_mean = scaler_params[mean_keys[0]][non_rad_idx]
                        non_rad_std = scaler_params[std_keys[0]][non_rad_idx]
                else:
                    print(f"  警告: 未找到非辐射通道的标准化参数，跳过反标准化")
                    denormalized[..., non_rad_idx] = data[..., non_rad_idx]
                    continue

            denormalized[..., non_rad_idx] = data[..., non_rad_idx] * non_rad_std + non_rad_mean
            print(f"  非辐射通道{non_rad_idx}: mean={non_rad_mean:.6f}, std={non_rad_std:.6f}")

        except (KeyError, IndexError) as e:
            print(f"  警告: 非辐射通道{non_rad_idx}反标准化失败: {e}")
            denormalized[..., non_rad_idx] = data[..., non_rad_idx]

    return denormalized


# =================== 评估指标计算 ===================
def calculate_metrics(y_true, y_pred, mask, channel_names, rad_indices=[2, 3]):
    """计算各种评估指标"""
    metrics = {}

    for i, channel_name in enumerate(channel_names):
        if i < y_true.shape[-1] and i < y_pred.shape[-1]:
            true_flat = y_true[..., i].flatten()
            pred_flat = y_pred[..., i].flatten()

            # 对于辐射通道，只在白天区域计算指标
            if i in rad_indices and mask is not None:
                mask_flat = mask.flatten()
                day_indices = mask_flat > 0.5
                if np.sum(day_indices) > 0:
                    true_flat = true_flat[day_indices]
                    pred_flat = pred_flat[day_indices]
                else:
                    # 如果没有白天区域，跳过该通道
                    metrics[channel_name] = {
                        'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan, 'Bias': np.nan
                    }
                    continue

            # 计算指标
            mae = mean_absolute_error(true_flat, pred_flat)
            rmse = np.sqrt(mean_squared_error(true_flat, pred_flat))
            r2 = r2_score(true_flat, pred_flat)
            bias = np.mean(pred_flat - true_flat)

            metrics[channel_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2,
                'Bias': bias
            }

    return metrics


# =================== 可视化函数 ===================
def visualize_predictions(y_true, y_pred, masks, metrics, save_dir, sample_indices=[0, 50, 100]):
    """可视化预测结果"""
    channel_names = ['u10', 'v10', 'ssrd', 'fdir']

    for sample_idx in sample_indices:
        if sample_idx >= len(y_true):
            continue

        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle(f'NODE-Only预测结果对比 - 样本 {sample_idx}', fontsize=16, fontweight='bold')

        for i, channel_name in enumerate(channel_names):
            # 真实值
            im1 = axes[0, i].imshow(y_true[sample_idx, :, :, i], cmap='viridis')
            axes[0, i].set_title(f'{channel_name} - 真实值')
            axes[0, i].axis('off')
            plt.colorbar(im1, ax=axes[0, i], shrink=0.8)

            # 预测值
            im2 = axes[1, i].imshow(y_pred[sample_idx, :, :, i], cmap='viridis')
            axes[1, i].set_title(f'{channel_name} - 预测值')
            axes[1, i].axis('off')
            plt.colorbar(im2, ax=axes[1, i], shrink=0.8)

            # 误差
            error = y_pred[sample_idx, :, :, i] - y_true[sample_idx, :, :, i]
            im3 = axes[2, i].imshow(error, cmap='RdBu_r', vmin=-np.abs(error).max(), vmax=np.abs(error).max())
            axes[2, i].set_title(f'{channel_name} - 误差')
            axes[2, i].axis('off')
            plt.colorbar(im3, ax=axes[2, i], shrink=0.8)

        plt.tight_layout()
        plt.savefig(f'{save_dir}/node_only_prediction_sample_{sample_idx}.png', dpi=300, bbox_inches='tight')
        plt.close()


def plot_metrics_comparison(metrics, save_dir):
    """绘制指标对比图"""
    channel_names = list(metrics.keys())
    metric_names = ['MAE', 'RMSE', 'R2', 'Bias']

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('NODE-Only模型评估指标', fontsize=16, fontweight='bold')

    for idx, metric_name in enumerate(metric_names):
        ax = axes[idx // 2, idx % 2]

        values = [metrics[ch][metric_name] for ch in channel_names if not np.isnan(metrics[ch][metric_name])]
        valid_channels = [ch for ch in channel_names if not np.isnan(metrics[ch][metric_name])]

        if values:
            bars = ax.bar(valid_channels, values, alpha=0.7,
                          color=['skyblue', 'lightcoral', 'lightgreen', 'gold'][:len(values)])
            ax.set_title(f'{metric_name}')
            ax.set_ylabel(metric_name)

            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{metric_name} (No Data)')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/node_only_metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_scatter_plots(y_true, y_pred, masks, save_dir, rad_indices=[2, 3]):
    """绘制散点图"""
    channel_names = ['u10', 'v10', 'ssrd', 'fdir']

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('NODE-Only预测vs真实值散点图', fontsize=16, fontweight='bold')

    for i, channel_name in enumerate(channel_names):
        ax = axes[i // 2, i % 2]

        true_flat = y_true[..., i].flatten()
        pred_flat = y_pred[..., i].flatten()

        # 对于辐射通道，只显示白天区域
        if i in rad_indices and masks is not None:
            mask_flat = masks.flatten()
            day_indices = mask_flat > 0.5
            if np.sum(day_indices) > 0:
                true_flat = true_flat[day_indices]
                pred_flat = pred_flat[day_indices]

        # 采样显示（如果数据点太多）
        if len(true_flat) > 10000:
            indices = np.random.choice(len(true_flat), 10000, replace=False)
            true_flat = true_flat[indices]
            pred_flat = pred_flat[indices]

        ax.scatter(true_flat, pred_flat, alpha=0.5, s=1)
        ax.plot([true_flat.min(), true_flat.max()], [true_flat.min(), true_flat.max()], 'r--', lw=2)
        ax.set_xlabel('真实值')
        ax.set_ylabel('预测值')
        ax.set_title(f'{channel_name}')
        ax.grid(True, alpha=0.3)

        # 计算R²
        if len(true_flat) > 0:
            r2 = r2_score(true_flat, pred_flat)
            ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.tight_layout()
    plt.savefig(f'{save_dir}/node_only_scatter_plots.png', dpi=300, bbox_inches='tight')
    plt.close()


# =================== 主预测函数 ===================
def predict_node_only():
    """NODE-Only模型预测"""

    print("🔮 开始NODE-Only模型预测")
    print("=" * 60)

    # 加载模型检查点
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件不存在: {MODEL_PATH}")
        return

    print(f"📥 加载模型: {MODEL_PATH}")

    # 🔧 关键修复：添加 weights_only=False 参数
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        print("✅ 模型加载成功！(使用 weights_only=False)")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 获取模型配置
    model_config = checkpoint['model_config']
    hyperparams = checkpoint['hyperparams']
    error_compensator_info = checkpoint.get('error_compensator', None)

    print(f"🔍 模型配置:")
    print(f"  ConvLSTM启用: {model_config.get('convlstm_enabled', True)}")
    print(f"  隐藏维度: {model_config['hidden_dim']}")
    print(f"  NODE层数: {model_config['num_layers']}")
    print(f"  ODE积分时间: {model_config['ode_time']}")
    print(f"  注意力头数: {model_config['num_heads']}")
    print(f"  辐射通道: {model_config['rad_indices']}")

    # 初始化模型
    model = NODEOnlyModel(
        input_channels=model_config['input_channels'],
        hidden_dim=model_config['hidden_dim'],
        output_channels=model_config['output_channels'],
        seq_len=model_config['seq_len'],
        ode_time=model_config['ode_time'],
        num_layers=model_config['num_layers'],
        num_heads=model_config['num_heads'],
        dropout=model_config['dropout'],
        rad_indices=model_config['rad_indices']
    ).to(DEVICE)

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✅ NODE-Only模型加载成功!")
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  训练轮数: {checkpoint['epoch']}")
    print(f"  最佳验证损失: {checkpoint['best_val_loss']:.6f}")

    # 初始化误差补偿器
    error_compensator = MAERadiationErrorCompensator(error_compensator_info)

    # 加载测试数据
    test_dataset = SlidingWindowDataset(
        "./preprocessed_v5_sliding/X_test.npy",
        "./preprocessed_v5_sliding/Y_test.npy",
        "./preprocessed_v5_sliding/scalers.npz",
        "./preprocessed_v5_sliding/solar_masks.npy"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        drop_last=False
    )

    print(f"\n🔮 开始预测...")
    start_time = time.time()

    # 存储预测结果
    all_predictions = []
    all_targets = []
    all_masks = []

    with torch.no_grad():
        for batch_idx, (model_input, y_true, mask) in enumerate(test_loader):
            model_input = model_input.to(DEVICE, non_blocking=True)
            y_true = y_true.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            # 模型预测
            raw_pred = model(model_input)

            # 调整维度
            if len(raw_pred.shape) > 4:
                raw_pred = raw_pred.reshape(raw_pred.size(0), -1, raw_pred.size(-2), raw_pred.size(-1))

            # 应用物理约束
            pred = apply_physics_constraints(raw_pred, mask, model_config['rad_indices'])

            # 应用误差补偿
            compensated_pred = error_compensator.apply_compensation(pred, mask)

            # 转换为numpy并存储
            pred_np = compensated_pred.cpu().numpy()  # [B, C, H, W]
            target_np = y_true.cpu().numpy()  # [B, C, H, W]
            mask_np = mask.cpu().numpy()  # [B, H, W]

            # 转换维度为 [B, H, W, C]
            pred_np = np.transpose(pred_np, (0, 2, 3, 1))
            target_np = np.transpose(target_np, (0, 2, 3, 1))

            all_predictions.append(pred_np)
            all_targets.append(target_np)
            all_masks.append(mask_np)

            if (batch_idx + 1) % 50 == 0:
                print(f"  已处理批次: {batch_idx + 1}/{len(test_loader)}")

    # 合并所有批次
    predictions = np.concatenate(all_predictions, axis=0)  # [N, H, W, C]
    targets = np.concatenate(all_targets, axis=0)  # [N, H, W, C]
    masks = np.concatenate(all_masks, axis=0)  # [N, H, W]

    prediction_time = time.time() - start_time
    print(f"✅ 预测完成! 耗时: {prediction_time:.2f}秒")
    print(f"  预测结果形状: {predictions.shape}")
    print(f"  目标结果形状: {targets.shape}")
    print(f"  掩码形状: {masks.shape}")

    # 🔧 修复的反标准化
    print(f"\n🔄 反标准化处理...")
    main_params = test_dataset.main_params
    try:
        predictions_denorm = denormalize_data(predictions, main_params, main_params['rad_indices'],
                                              main_params['non_rad_indices'])
        targets_denorm = denormalize_data(targets, main_params, main_params['rad_indices'],
                                          main_params['non_rad_indices'])
        print("✅ 反标准化完成!")
    except Exception as e:
        print(f"⚠️ 反标准化失败，使用原始标准化数据: {e}")
        predictions_denorm = predictions
        targets_denorm = targets

    # 计算评估指标
    print(f"\n📊 计算评估指标...")
    channel_names = ['u10', 'v10', 'ssrd', 'fdir']
    metrics = calculate_metrics(targets_denorm, predictions_denorm, masks, channel_names, model_config['rad_indices'])

    # 打印指标
    print(f"\n📈 NODE-Only模型评估结果:")
    print("=" * 80)
    for channel_name, channel_metrics in metrics.items():
        print(f"{channel_name}:")
        for metric_name, value in channel_metrics.items():
            if not np.isnan(value):
                print(f"  {metric_name}: {value:.6f}")
            else:
                print(f"  {metric_name}: N/A")
        print("-" * 40)

    # 保存结果
    print(f"\n💾 保存预测结果...")

    # 保存原始预测结果
    np.save(f'{RESULTS_DIR}/node_only_predictions_raw.npy', predictions)
    np.save(f'{RESULTS_DIR}/node_only_targets_raw.npy', targets)
    np.save(f'{RESULTS_DIR}/node_only_masks.npy', masks)

    # 保存反标准化结果
    np.save(f'{RESULTS_DIR}/node_only_predictions_denorm.npy', predictions_denorm)
    np.save(f'{RESULTS_DIR}/node_only_targets_denorm.npy', targets_denorm)

    # 保存指标
    import json
    metrics_serializable = {}
    for ch, ch_metrics in metrics.items():
        metrics_serializable[ch] = {}
        for metric, value in ch_metrics.items():
            metrics_serializable[ch][metric] = float(value) if not np.isnan(value) else None

    with open(f'{RESULTS_DIR}/node_only_metrics.json', 'w') as f:
        json.dump(metrics_serializable, f, indent=2)

    # 保存模型信息
    model_info = {
        'model_type': 'NODE-Only (No ConvLSTM)',
        'model_config': model_config,
        'hyperparams': hyperparams,
        'training_epochs': checkpoint['epoch'],
        'best_val_loss': float(checkpoint['best_val_loss']),
        'prediction_time': prediction_time,
        'total_samples': len(predictions),
        'parameter_count': sum(p.numel() for p in model.parameters())
    }

    with open(f'{RESULTS_DIR}/node_only_model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)

    # 生成可视化
    print(f"\n🎨 生成可视化结果...")

    # 预测结果对比
    visualize_predictions(targets_denorm, predictions_denorm, masks, metrics, RESULTS_DIR)

    # 指标对比图
    plot_metrics_comparison(metrics, RESULTS_DIR)

    # 散点图
    plot_scatter_plots(targets_denorm, predictions_denorm, masks, RESULTS_DIR, model_config['rad_indices'])

    print(f"\n🎉 NODE-Only预测完成!")
    print("=" * 60)
    print(f"结果保存目录: {RESULTS_DIR}")
    print(f"核心特点:")
    print(f"  ❌ ConvLSTM: 已完全移除")
    print(f"  ✅ NODE: 保留连续时间建模")
    print(f"  ✅ 注意力: 保留时空注意力机制")
    print(f"  ✅ 物理约束: 保留辐射物理特性")
    print(f"  🔧 时序处理: 3D卷积替代")

    # 总结关键指标
    print(f"\n📊 关键评估指标总结:")
    for ch in ['ssrd', 'fdir']:  # 重点关注辐射通道
        if ch in metrics and not np.isnan(metrics[ch]['MAE']):
            print(f"  {ch} MAE: {metrics[ch]['MAE']:.6f}")
            print(f"  {ch} R²: {metrics[ch]['R2']:.6f}")

    return predictions_denorm, targets_denorm, masks, metrics


# ----------------- 主执行入口 -----------------
if __name__ == "__main__":
    print("🎯 NODE-Only模型预测程序 (修复版)")
    print("📍 模型特点:")
    print("  ❌ 移除ConvLSTM时序状态管理")
    print("  ✅ 保留NODE连续时间建模")
    print("  ✅ 保留双注意力机制")
    print("  ✅ 保留物理约束")
    print("  🔧 3D卷积处理时空关系")

    print(f"\n📁 结果将保存到: {RESULTS_DIR}")
    print(f"🔧 修复内容: 自适应反标准化函数")

    try:
        predictions, targets, masks, metrics = predict_node_only()

        print(f"\n✅ 预测程序执行成功!")
        print(f"   - 预测样本数: {len(predictions)}")
        print(f"   - 结果文件已保存")
        print(f"   - 可视化图表已生成")

    except Exception as e:
        print(f"\n❌ 预测过程中出现错误: {e}")
        import traceback

        traceback.print_exc()
