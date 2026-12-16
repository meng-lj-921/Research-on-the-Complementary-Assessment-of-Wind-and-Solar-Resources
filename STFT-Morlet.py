import numpy as np
import xarray as xr
import pywt  # 使用pywt进行小波变换
import os
from datetime import datetime
from scipy.signal import stft

# 路径配置
era5_data_dir = "D:\\project1\\ERA5"  # 输入ERA5数据路径
output_dir = "D:\\project1\\ERA5"  # 特征保存目录
os.makedirs(output_dir, exist_ok=True)


# 时间解析函数：从文件名提取时间
def get_datetime_from_filename(filename):
    parts = filename.split("_")
    dt_str = "_".join(parts[-4:]).replace(".nc", "")
    return datetime.strptime(dt_str, "%Y_%m_%d_%H")


# STFT变换：提取STFT特征
def stft_features(ts):

    f, t, Zxx = stft(ts, nperseg=24)
    energy = np.abs(Zxx).mean(axis=0)
    return energy


# Morlet小波变换：提取Morlet小波特征
def morlet_features(ts, sensitivity=2.0):
    scales = np.arange(1, 32)
    wavelet = pywt.ContinuousWavelet('morl')
    coeffs, freqs = pywt.cwt(ts, scales, wavelet)
    energy = np.abs(coeffs).mean(axis=0)
    threshold = energy.mean() + sensitivity * energy.std()
    idx = np.where(energy > threshold)[0]
    return idx


# 计算瞬时辐射（每小时的辐射变化）
def compute_instantaneous_radiation(ssrd):
    ssrd_instant = (ssrd[1:] - ssrd[:-1]) / 3600  # 计算每小时的辐射变化
    return ssrd_instant


# 提取特征：遍历ERA5数据，提取STFT和Morlet特征
def extract_features_from_era5():
    for month in range(1, 6):  # 处理1到5月
        print(f"[INFO] 正在处理 {month} 月数据")
        month_dir = os.path.join(era5_data_dir, f"{month:02d}")  # 月份文件夹

        # 检查文件夹是否存在
        if not os.path.exists(month_dir):
            print(f"[WARNING] 文件夹 {month_dir} 不存在，跳过")
            continue

        # 加载该月所有NC文件
        nc_files = [f for f in os.listdir(month_dir) if f.endswith(".nc")]
        for file in nc_files:
            file_path = os.path.join(month_dir, file)
            print(f"[INFO] 处理文件: {file_path}")

            # 根据文件名加载数据
            if 'stepType-accum' in file:
                ds = xr.open_dataset(file_path)
                ssrd = ds['ssrd'].values  # 辐射数据
                ssrd_instant = compute_instantaneous_radiation(ssrd)
                stft_feat = stft_features(ssrd_instant)

                # 保存STFT特征
                np.save(os.path.join(output_dir, f"stft_features_{month:02d}_{file}.npy"), stft_feat)

            elif 'stepType-instant' in file:
                ds = xr.open_dataset(file_path)
                u10 = ds['u10'].values
                v10 = ds['v10'].values
                morlet_u10 = morlet_features(u10.flatten())  # 展平多维数据
                morlet_v10 = morlet_features(v10.flatten())

                # 保存Morlet特征
                np.save(os.path.join(output_dir, f"morlet_features_u10_{month:02d}_{file}.npy"), morlet_u10)
                np.save(os.path.join(output_dir, f"morlet_features_v10_{month:02d}_{file}.npy"), morlet_v10)

        print(f"[INFO] {month:02d} 月特征提取完成，数据已保存。")


if __name__ == "__main__":
    extract_features_from_era5()
