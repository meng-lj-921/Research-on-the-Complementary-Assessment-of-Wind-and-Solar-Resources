import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from windrose import WindroseAxes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===== English font settings =====
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
print("Using English font: DejaVu Sans")

# ===== seaborn style settings =====
sns.set_style("whitegrid")

# ===== SA-ConvLSTM数据路径 =====
RESULTS_FILE = './sa_convlstm_results/sa_convlstm_predictions.npz'
OUTPUT_DIR = './sa_convlstm_wind_analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===== 数据加载 =====
def load_sa_convlstm_data():
    """加载SA-ConvLSTM预测结果"""
    print("Loading SA-ConvLSTM prediction data...")

    if not os.path.exists(RESULTS_FILE):
        print(f"❌ File not found: {RESULTS_FILE}")
        print("Please run SA-ConvLSTM prediction script first!")
        return None, None, None

    try:
        data = np.load(RESULTS_FILE, allow_pickle=True)

        predictions = data['predictions']  # [B, H, W, C] - 反标准化预测结果
        targets = data['targets']  # [B, H, W, C] - 反标准化真实值
        masks = data['masks']  # [B, H, W] - 太阳掩码

        print("✅ SA-ConvLSTM data loaded successfully!")
        print(f"  Predictions shape: {predictions.shape}")
        print(f"  Targets shape: {targets.shape}")
        print(f"  Masks shape: {masks.shape}")

        # 检查数据范围
        print(f"\n📊 Data range check:")
        channel_names = ['u10', 'v10', 'ssrd', 'fdir']
        for i, name in enumerate(channel_names):
            pred_range = f"[{predictions[..., i].min():.3f}, {predictions[..., i].max():.3f}]"
            target_range = f"[{targets[..., i].min():.3f}, {targets[..., i].max():.3f}]"
            print(f"  {name}: Pred {pred_range}, True {target_range}")

        return predictions, targets, masks

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None, None


# ===== 风速雷达图（增强版12个指标点）=====
def plot_enhanced_wind_radar(predictions, targets, masks):
    """绘制增强的风速雷达图"""
    print("Generating enhanced wind speed radar chart...")

    def calc_comprehensive_metrics(true, pred):
        """计算全面的评估指标"""
        # Flatten arrays
        true_flat = true.flatten()
        pred_flat = pred.flatten()

        # Remove invalid values
        valid_mask = ~(np.isnan(true_flat) | np.isnan(pred_flat) | np.isinf(true_flat) | np.isinf(pred_flat))
        true_flat = true_flat[valid_mask]
        pred_flat = pred_flat[valid_mask]

        if len(true_flat) == 0:
            return [0.5] * 12  # Return neutral values if no valid data

        # Basic metrics
        mae = mean_absolute_error(true_flat, pred_flat)
        rmse = np.sqrt(mean_squared_error(true_flat, pred_flat))
        r2 = r2_score(true_flat, pred_flat)
        corr = np.corrcoef(true_flat, pred_flat)[0, 1] if len(true_flat) > 1 else 0

        # Additional metrics
        mape = np.mean(np.abs((true_flat - pred_flat) / (np.abs(true_flat) + 1e-8))) * 100
        bias = np.mean(pred_flat - true_flat)

        # Normalized metrics
        data_range = np.max(true_flat) - np.min(true_flat)
        if data_range == 0:
            data_range = 1.0  # Avoid division by zero

        nrmse = rmse / data_range * 100
        std_ratio = np.std(pred_flat) / (np.std(true_flat) + 1e-8)

        # Index of Agreement (Willmott, 1981)
        mean_true = np.mean(true_flat)
        numerator = np.sum((pred_flat - true_flat) ** 2)
        denominator = np.sum((np.abs(pred_flat - mean_true) + np.abs(true_flat - mean_true)) ** 2)
        ioa = 1 - (numerator / (denominator + 1e-8))

        # Nash-Sutcliffe Efficiency
        nse = 1 - (np.sum((true_flat - pred_flat) ** 2) /
                   (np.sum((true_flat - mean_true) ** 2) + 1e-8))

        # Relative error
        rel_error = np.mean(np.abs(pred_flat - true_flat) / (np.abs(true_flat) + 1e-8))

        # Variance ratio
        var_ratio = abs(1 - np.var(pred_flat) / (np.var(true_flat) + 1e-8))

        # Return normalized values (0-1, where 0 is better for most metrics)
        return [
            mae / (data_range + 1e-8),  # Normalized MAE
            rmse / (data_range + 1e-8),  # Normalized RMSE
            min(mape / 100, 1.0),  # MAPE (capped at 100%)
            abs(bias) / (data_range + 1e-8),  # Normalized Bias
            max(0, min(1 - r2, 1.0)),  # 1 - R² (capped at 0-1)
            max(0, 1 - abs(corr)),  # 1 - |Correlation|
            min(nrmse / 100, 1.0),  # NRMSE (capped at 100%)
            min(abs(1 - std_ratio), 1.0),  # |1 - STD Ratio|
            max(0, min(1 - ioa, 1.0)),  # 1 - Index of Agreement
            max(0, min(1 - nse, 1.0)),  # 1 - Nash-Sutcliffe
            min(rel_error, 1.0),  # Relative Error
            min(var_ratio, 1.0)  # Variance Ratio
        ]

    # Extract wind data (channels 0 and 1)
    u_true = targets[..., 0]  # [B, H, W]
    u_pred = predictions[..., 0]
    v_true = targets[..., 1]
    v_pred = predictions[..., 1]

    # Metric names (12 metrics for comprehensive evaluation)
    metrics_names = [
        'Norm. MAE', 'Norm. RMSE', 'MAPE%', 'Norm. Bias',
        '1 - R²', '1 - |Corr|', 'NRMSE%', '|1-STD Ratio|',
        '1 - IoA', '1 - NSE', 'Rel. Error', 'Var. Ratio'
    ]

    # Create angles for radar chart (12 points)
    theta = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False)

    # Create figure with enhanced styling
    fig, axes = plt.subplots(1, 2, subplot_kw=dict(polar=True), figsize=(20, 10))
    fig.suptitle('SA-ConvLSTM Wind Speed Performance Radar Chart\n(Self-Attention ConvLSTM without Neural ODE)',
                 fontsize=20, fontweight='bold', y=0.95)

    # Enhanced color scheme
    colors = {
        'u_wind': '#E74C3C',  # Red for U-wind
        'v_wind': '#3498DB'  # Blue for V-wind
    }

    for idx, (var_name, t, p, color_key) in enumerate([
        ('U-Wind Speed', u_true, u_pred, 'u_wind'),
        ('V-Wind Speed', v_true, v_pred, 'v_wind')
    ]):
        # Calculate metrics
        metrics_pred = calc_comprehensive_metrics(t, p)

        # Add first point at the end to close the polygon
        values_pred = np.array(metrics_pred + [metrics_pred[0]])
        angles = np.concatenate([theta, [theta[0]]])

        ax = axes[idx]

        # Plot with enhanced styling
        line_pred = ax.plot(angles, values_pred, 'o-', label=f'SA-ConvLSTM {var_name}',
                            color=colors[color_key], linewidth=4, markersize=12,
                            markerfacecolor='white', markeredgecolor=colors[color_key],
                            markeredgewidth=3, alpha=0.9)

        # Fill area with gradient effect
        ax.fill(angles, values_pred, alpha=0.25, color=colors[color_key])

        # Customize grid and appearance
        ax.set_xticks(theta)
        ax.set_xticklabels(metrics_names, fontsize=12, fontweight='bold')

        # Set radial limits and ticks
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'],
                           fontsize=11, alpha=0.8)

        # Add title with model info
        ax.set_title(f'{var_name}\n(SA-ConvLSTM Model)',
                     fontsize=16, fontweight='bold', pad=30)

        # Enhanced legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15),
                  fontsize=13, frameon=True, fancybox=True, shadow=True)

        # Customize grid
        ax.grid(True, alpha=0.5, linewidth=1.8)
        ax.set_facecolor('#FAFAFA')

        # Add performance summary text
        avg_performance = np.mean(metrics_pred)
        r2_val = 1 - metrics_pred[4]  # R² value
        performance_text = f'Avg Error: {avg_performance:.3f}\nR²: {r2_val:.3f}'
        ax.text(0.02, 0.98, performance_text, transform=ax.transAxes,
                fontsize=12, bbox=dict(boxstyle="round,pad=0.4",
                                       facecolor="white", alpha=0.9, edgecolor=colors[color_key], linewidth=2),
                verticalalignment='top', fontweight='bold')

    # Add comprehensive explanation
    explanation = (
        'Note: All metrics normalized to 0-1 scale. Values closer to center (0) indicate better performance.\n'
        'SA-ConvLSTM: Self-Attention ConvLSTM without Neural ODE component for computational efficiency.\n'
        'Metrics include accuracy, bias, correlation, and distributional similarity measures.')

    fig.text(0.5, 0.02, explanation, ha='center', fontsize=12,
             style='italic', alpha=0.9, bbox=dict(boxstyle="round,pad=0.6",
                                                  facecolor="#F5F5F5", alpha=0.9, edgecolor='gray', linewidth=1))

    plt.tight_layout()
    filename = f"{OUTPUT_DIR}/sa_convlstm_enhanced_wind_radar.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"✅ Enhanced SA-ConvLSTM wind speed radar chart saved: {filename}")


# ===== 风能玫瑰图 =====
def calculate_wind_speed_direction(u, v):
    """计算风速和风向"""
    speed = np.sqrt(u ** 2 + v ** 2)
    direction = (np.arctan2(u, v) * 180 / np.pi) % 360
    return speed.flatten(), direction.flatten()


def plot_enhanced_wind_rose(predictions, targets, masks):
    """绘制增强的风能玫瑰图"""
    print("Generating enhanced wind rose plots...")

    u10_true = targets[..., 0]
    v10_true = targets[..., 1]
    u10_pred = predictions[..., 0]
    v10_pred = predictions[..., 1]

    data_dict = {
        'True Values': calculate_wind_speed_direction(u10_true, v10_true),
        'SA-ConvLSTM Prediction': calculate_wind_speed_direction(u10_pred, v10_pred)
    }

    # Enhanced color palette
    colors = ['#2E86AB', '#F18F01']  # Blue for true, Orange for prediction

    for i, (name, (speed, direction)) in enumerate(data_dict.items()):
        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw=dict(projection="windrose"))

        # Create wind rose with enhanced styling
        bars = ax.bar(direction, speed, normed=True, opening=0.8, edgecolor='white',
                      linewidth=0.8, cmap=plt.cm.viridis, alpha=0.85)

        ax.set_title(f'{name} - Wind Rose Plot\n(SA-ConvLSTM Model)',
                     fontsize=18, fontweight='bold', pad=30)

        # Customize appearance
        legend = ax.set_legend(title='Wind Speed (m/s)', loc='upper left',
                               bbox_to_anchor=(1.1, 1), fontsize=12)
        legend.get_title().set_fontweight('bold')
        legend.get_title().set_fontsize(13)

        # Add model info
        model_info = ('Architecture: Self-Attention + ConvLSTM\n'
                      'Neural ODE: Removed for efficiency\n'
                      'Focus: Spatial-temporal attention')
        ax.text(0.02, 0.98, model_info, transform=ax.transAxes,
                fontsize=11, bbox=dict(boxstyle="round,pad=0.4",
                                       facecolor="lightyellow", alpha=0.95, edgecolor='orange'),
                verticalalignment='top', fontweight='bold')

        filename = f"{OUTPUT_DIR}/sa_convlstm_windrose_{name.lower().replace(' ', '_').replace('-', '_')}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✅ Enhanced SA-ConvLSTM wind rose plot saved: {filename}")


# ===== 风速散点图对比 =====
def plot_wind_scatter_comparison(predictions, targets, masks):
    """绘制风速预测vs真实值散点图"""
    print("Generating wind speed scatter comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('SA-ConvLSTM Wind Speed Prediction vs True Values', fontsize=16, fontweight='bold')

    channel_names = ['U-Wind Speed (m/s)', 'V-Wind Speed (m/s)']
    colors = ['#E74C3C', '#3498DB']

    for i, (name, color) in enumerate(zip(channel_names, colors)):
        true_flat = targets[..., i].flatten()
        pred_flat = predictions[..., i].flatten()

        # Remove invalid values
        valid_mask = np.isfinite(true_flat) & np.isfinite(pred_flat)
        true_valid = true_flat[valid_mask]
        pred_valid = pred_flat[valid_mask]

        if len(true_valid) > 0:
            # Sample for visualization (to avoid overcrowding)
            n_points = min(8000, len(true_valid))
            indices = np.random.choice(len(true_valid), n_points, replace=False)
            sample_true = true_valid[indices]
            sample_pred = pred_valid[indices]

            ax = axes[i]
            ax.scatter(sample_true, sample_pred, alpha=0.6, s=2, color=color)

            # Perfect prediction line
            min_val = min(sample_true.min(), sample_pred.min())
            max_val = max(sample_true.max(), sample_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8, label='Perfect Prediction')

            # Calculate and display R²
            r2 = r2_score(true_valid, pred_valid)
            rmse = np.sqrt(mean_squared_error(true_valid, pred_valid))

            ax.set_xlabel('True Values', fontsize=12, fontweight='bold')
            ax.set_ylabel('Predicted Values', fontsize=12, fontweight='bold')
            ax.set_title(f'{name}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend()

            # Add statistics box
            stats_text = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nSamples = {len(true_valid):,}'
            ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9),
                    verticalalignment='top', fontsize=11, fontweight='bold')

    plt.tight_layout()
    filename = f"{OUTPUT_DIR}/sa_convlstm_wind_scatter_comparison.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Wind speed scatter comparison saved: {filename}")


# ===== 主函数 =====
def main():
    """主函数"""
    print("🎯 SA-ConvLSTM Wind Speed Enhanced Visualization")
    print("=" * 60)

    # 加载数据
    predictions, targets, masks = load_sa_convlstm_data()

    if predictions is None:
        print("❌ Cannot proceed without data. Please run SA-ConvLSTM prediction first.")
        return

    # 生成可视化
    plot_enhanced_wind_radar(predictions, targets, masks)
    plot_enhanced_wind_rose(predictions, targets, masks)
    plot_wind_scatter_comparison(predictions, targets, masks)

    print("✅ SA-ConvLSTM wind analysis visualization completed!")
    print(f"📁 All results saved to: {OUTPUT_DIR}")

    # 输出基本统计信息
    print(f"\n📊 Basic Wind Speed Statistics:")
    wind_channels = ['U-Wind', 'V-Wind']
    for i, name in enumerate(wind_channels):
        true_data = targets[..., i].flatten()
        pred_data = predictions[..., i].flatten()

        # Remove invalid values
        valid_mask = np.isfinite(true_data) & np.isfinite(pred_data)
        true_valid = true_data[valid_mask]
        pred_valid = pred_data[valid_mask]

        if len(true_valid) > 0:
            r2 = r2_score(true_valid, pred_valid)
            rmse = np.sqrt(mean_squared_error(true_valid, pred_valid))
            mae = mean_absolute_error(true_valid, pred_valid)

            print(f"  {name}:")
            print(f"    R² = {r2:.4f}")
            print(f"    RMSE = {rmse:.4f} m/s")
            print(f"    MAE = {mae:.4f} m/s")


if __name__ == "__main__":
    main()
