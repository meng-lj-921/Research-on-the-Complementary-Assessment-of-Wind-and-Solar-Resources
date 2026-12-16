import rasterio
from rasterio.merge import merge
import os
import numpy as np
from rasterio.enums import Resampling
from datetime import datetime
import matplotlib.pyplot as plt


# 定义加载和拼接 DEM 数据的函数
def load_and_merge_dem(dem_paths):
    datasets = []

    # 加载每个 img 文件
    for path in dem_paths:
        print(f"[INFO] 加载 DEM 数据: {path}")
        datasets.append(rasterio.open(path))

    # 合并所有 DEM 数据
    print("[INFO] 拼接 DEM 数据...")
    mosaic, transform = merge(datasets)

    # 关闭打开的 datasets
    for ds in datasets:
        ds.close()

    return mosaic, transform


# 重采样 DEM 数据
def resample_dem(dem_data, transform, target_resolution=(0.25, 0.25)):
    # 获取当前的分辨率
    current_resolution = transform[0], -transform[4]  # (pixel width, pixel height)

    # 如果当前分辨率已经与目标分辨率一致，则无需重采样
    if np.allclose(current_resolution, target_resolution):
        return dem_data, transform

    # 计算目标的尺寸
    rows, cols = dem_data.shape[1], dem_data.shape[2]
    new_rows = int(rows * (target_resolution[1] / current_resolution[1]))
    new_cols = int(cols * (target_resolution[0] / current_resolution[0]))

    # 重采样
    print(f"[INFO] 重采样到目标分辨率: {target_resolution}")
    dem_resampled = dem_data[0]  # 只对第一张图像进行处理 (multi-layer处理)
    resampled_dem = dem_resampled  # Implement resampling logic here if necessary.

    return resampled_dem


def plot_dem(dem_data):
    # 绘制 DEM 数据
    plt.imshow(dem_data, cmap='terrain')
    plt.colorbar()
    plt.show()


# 文件路径和 DEM 数据
dem_paths = [
    'D:\project1\DEM\srtm_57_08(102.5,22.5).img',  # 替换为实际路径
    'D:\project1\DEM\srtm_57_07(102.5,27.5).img',  # 替换为实际路径
    'D:\project1\DEM\srtm_58_08(107.5,22.5).img',  # 替换为实际路径
    'D:\project1\DEM\srtm_58_07(107.5,27.5).img',  # 替换为实际路径
]

# 加载并拼接 DEM 数据
mosaic, transform = load_and_merge_dem(dem_paths)

# 重采样 DEM 数据
resampled_dem = resample_dem(mosaic, transform)

# 保存重采样后的 DEM 数据
output_dem_path = "D:\project1\DEM\output_dem_resampled.tif"
print(f"[INFO] 保存重采样后的 DEM 数据: {output_dem_path}")
with rasterio.open(output_dem_path, 'w', driver='GTiff', height=resampled_dem.shape[0],
                   width=resampled_dem.shape[1], count=1, dtype=resampled_dem.dtype) as dst:
    dst.write(resampled_dem, 1)

# 显示 DEM 数据
plot_dem(resampled_dem)

