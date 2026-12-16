import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 定义文件路径
files = {
    'Ultra Fast Mamba': 'ultra_fast_mamba_weather_model_final_history.npz',
    'CNN-GRU-LSTM': 'cnn_gru_lstm_weather_model_final_history.npz',
    'COA-CNN-LSTM': 'coa_cnn_lstm_weather_model_final_history.npz',
    'BiLSTM': 'bilstm_weather_model_final_history.npz',
    'SA-ConvLSTM (主模型)': 'sa_convlstm_simplified_node_model_final_history.npz'
}


def check_npz_file(file_path, model_name):
    """检查npz文件"""
    print(f"\n{'=' * 50}")
    print(f"检查文件: {model_name}")
    print(f"{'=' * 50}")

    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return None

    # 直接允许pickle加载
    data = np.load(file_path, allow_pickle=True)
    print(f"✅ 文件加载成功")
    print(f"📋 包含的数据键: {list(data.keys())}")

    for key in data.keys():
        arr = data[key]
        print(f"\n🔍 键 '{key}':")
        print(f"   - 数据类型: {arr.dtype}")
        print(f"   - 形状: {arr.shape}")

        if arr.dtype == 'object':
            if arr.shape == ():  # 标量对象
                obj = arr.item()
                print(f"   - 对象类型: {type(obj)}")
                if isinstance(obj, dict):
                    print(f"   - 字典键: {list(obj.keys())}")
        elif np.issubdtype(arr.dtype, np.number) and arr.size > 0:
            print(f"   - 最小值: {np.min(arr):.6f}")
            print(f"   - 最大值: {np.max(arr):.6f}")
            print(f"   - 均值: {np.mean(arr):.6f}")

            if len(arr.shape) == 1:
                print(f"   - 前5个值: {arr[:5]}")
                print(f"   - 后5个值: {arr[-5:]}")

    return data


def extract_metrics(all_data):
    """提取训练指标"""
    metrics = {}

    for model_name, data in all_data.items():
        if data is None:
            continue

        model_metrics = {}

        for key in data.keys():
            arr = data[key]

            # 直接的数值数组
            if arr.dtype != 'object' and len(arr.shape) == 1:
                model_metrics[key] = arr

            # 对象数组
            elif arr.dtype == 'object' and arr.shape == ():
                obj = arr.item()
                if isinstance(obj, dict):
                    for sub_key, sub_val in obj.items():
                        if isinstance(sub_val, (list, np.ndarray)):
                            sub_val = np.array(sub_val)
                            if len(sub_val.shape) == 1:
                                model_metrics[f"{key}_{sub_key}"] = sub_val

        metrics[model_name] = model_metrics

    return metrics


def plot_comparison(metrics):
    """绘制对比图"""
    # 定义颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # 收集所有指标类型
    all_metric_types = set()
    for model_metrics in metrics.values():
        all_metric_types.update(model_metrics.keys())

    print(f"\n发现的指标类型: {sorted(all_metric_types)}")

    # 绘制每种指标
    for metric_type in sorted(all_metric_types):
        plt.figure(figsize=(12, 8))

        for i, (model_name, model_metrics) in enumerate(metrics.items()):
            if metric_type in model_metrics:
                values = model_metrics[metric_type]
                plt.plot(values, label=model_name, linewidth=2,
                         color=colors[i % len(colors)], marker='o', markersize=4)

        plt.title(f'{metric_type.replace("_", " ").title()} 对比', fontsize=16)
        plt.xlabel('训练轮次 (Epoch)', fontsize=12)
        plt.ylabel(metric_type.replace("_", " ").title(), fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        print(f"✅ 已绘制 {metric_type} 对比图")


# 主执行代码
if __name__ == "__main__":
    print("🔍 开始检查NPZ文件...")

    # 检查所有文件
    all_data = {}
    for model_name, file_path in files.items():
        data = check_npz_file(file_path, model_name)
        all_data[model_name] = data

    # 提取指标并绘图
    metrics = extract_metrics(all_data)
    if any(metrics.values()):
        plot_comparison(metrics)
    else:
        print("❌ 未找到可用数据")

    print("🎯 完成！")
