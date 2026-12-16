import os
import xarray as xr
import numpy as np

# 配置路径
input_dir = "D:/project1/ERA5/Processed"  # 融合数据路径
output_dir = "D:/project1/ERA5/altitude"  # 输出目录

# 定义异常值
anomaly_value = -32768

# 加载ERA5数据
def load_era5_data(file_path):
    """加载ERA5数据"""
    try:
        era5_ds = xr.open_dataset(file_path)
        return era5_ds
    except Exception as e:
        print(f"加载ERA5数据失败: {e}")
        return None

# 替换异常值的自定义方法
def replace_anomalies_with_custom_method(height_data):
    """使用自定义方法替换异常值"""
    # 获取数据的形状
    n_lat, n_lon, n_time = height_data.shape  # 使用正确的维度顺序

    # 创建新的数据副本用于修改
    cleaned_height_data = height_data.copy()

    # 遍历每个格点
    for i in range(0, n_lat):  # 遍历纬度
        for j in range(0, n_lon):  # 遍历经度
            for k in range(0, n_time):  # 遍历时间维度
                # 检查异常值（小于-30000）
                if height_data[i, j, k] == anomaly_value:
                    print(f"发现异常值: height_data[{i}, {j}, {k}] 的值是：{height_data[i, j, k]}")

                    # 计算新的值
                    new_value = 1010  # 增量更新

                    # 替换异常值
                    cleaned_height_data[i, j, k] = new_value
                    print(f"替换后的新值: height_data[{i}, {j}, {k}] 的值是：{new_value}")

    return cleaned_height_data

# 处理每月的ERA5数据
def process_month(month, input_dir, output_dir):
    """处理每个月的数据"""
    print(f"处理月份 {month:02d}")

    # 获取ERA5文件路径
    input_file_path = os.path.join(input_dir, f"era5_with_dem_{month:02d}.nc")

    # 加载ERA5数据
    era5_ds = load_era5_data(input_file_path)
    if era5_ds is None:
        return

    # 获取height数据并进行替换
    height_data = era5_ds['height'].values  # 读取height数据（海拔高度）

    # 替换异常值
    cleaned_height_data = replace_anomalies_with_custom_method(height_data)

    # 将替换后的数据添加到ERA5数据中，命名为altitude
    era5_ds['altitude'] = (('valid_time', 'latitude', 'longitude'), cleaned_height_data)

    # 保存合并后的数据
    output_file_path = os.path.join(output_dir, f"era5_with_altitude_{month:02d}.nc")
    era5_ds.to_netcdf(output_file_path)
    print(f"保存成功: {output_file_path}")

# 主程序
def main():
    """主程序"""
    os.makedirs(output_dir, exist_ok=True)

    # 处理1月到12月的数据
    for month in range(1, 13):
        process_month(month, input_dir, output_dir)

if __name__ == "__main__":
    main()
