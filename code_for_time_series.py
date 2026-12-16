import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==================== 字体大小参数区域 ====================
# 🎨 所有字体设置（已放大一倍）
TITLE_FONT_SIZE = 28  # ⭐ 子图标题字号（原14 → 28）
LABEL_FONT_SIZE = 24  # ⭐ 坐标轴标签字号（原12 → 24）
TICK_FONT_SIZE = 20  # ⭐ 刻度字号（原10 → 20）
LEGEND_FONT_SIZE = 20  # ⭐ 图例字号（原10 → 20）
# =========================================================

# 生成模拟数据
np.random.seed(42)
time_steps = np.arange(0, 101)


# 生成4组不同的数据
def generate_data(base_range, fluctuation):
    """生成时间序列数据"""
    actual = base_range[0] + (base_range[1] - base_range[0]) * np.sin(time_steps / 10) + \
             np.random.normal(0, fluctuation, len(time_steps))
    original_pred = actual + np.random.normal(0, fluctuation * 1.5, len(time_steps))
    corrected_pred = actual + np.random.normal(0, fluctuation * 0.8, len(time_steps))
    return actual, original_pred, corrected_pred


# 数据1和2：速度数据 (m/s)
velocity1_actual, velocity1_orig, velocity1_corr = generate_data((-1.5, 0), 0.2)
velocity2_actual, velocity2_orig, velocity2_corr = generate_data((-1.0, 0.5), 0.25)

# 数据3和4：功率数据 (W/m²)
power1_actual, power1_orig, power1_corr = generate_data((20, 70), 8)
power2_actual, power2_orig, power2_corr = generate_data((10, 60), 10)

# 创建图形
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('时间序列预测对比图', fontsize=TITLE_FONT_SIZE + 4, fontweight='bold')

# 子图数据配置
plot_configs = [
    {
        'ax': axes[0, 0],
        'data': (velocity1_actual, velocity1_orig, velocity1_corr),
        'ylabel': '速度 (m/s)',
        'title': '速度变量1'
    },
    {
        'ax': axes[0, 1],
        'data': (velocity2_actual, velocity2_orig, velocity2_corr),
        'ylabel': '速度 (m/s)',
        'title': '速度变量2'
    },
    {
        'ax': axes[1, 0],
        'data': (power1_actual, power1_orig, power1_corr),
        'ylabel': '功率 (W/m²)',
        'title': '功率变量1'
    },
    {
        'ax': axes[1, 1],
        'data': (power2_actual, power2_orig, power2_corr),
        'ylabel': '功率 (W/m²)',
        'title': '功率变量2'
    }
]

# 绘制每个子图
for config in plot_configs:
    ax = config['ax']
    actual, orig_pred, corr_pred = config['data']

    # 绘制三条线
    ax.plot(time_steps, actual, 'k-', linewidth=2, label='真实值')
    ax.plot(time_steps, orig_pred, 'orange', linestyle='--', linewidth=2, label='原始预测')
    ax.plot(time_steps, corr_pred, 'green', linestyle='--', linewidth=2, label='校正预测')

    # 设置标题和标签（字体放大）
    ax.set_title(config['title'], fontsize=TITLE_FONT_SIZE, fontweight='bold', pad=15)
    ax.set_xlabel('时间步', fontsize=LABEL_FONT_SIZE, fontweight='bold')
    ax.set_ylabel(config['ylabel'], fontsize=LABEL_FONT_SIZE, fontweight='bold')

    # 设置刻度字体大小
    ax.tick_params(axis='both', which='major', labelsize=TICK_FONT_SIZE)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')

    # 添加图例（字体放大）
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc='best', framealpha=0.9)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.97])

# 保存图片
output_path = 'E:/project1/visualization/timeseries_comparison_large_font.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 图片已保存: {output_path}")

plt.show()

