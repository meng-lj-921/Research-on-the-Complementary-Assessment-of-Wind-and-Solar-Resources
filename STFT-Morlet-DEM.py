import numpy as np
import os
import xarray as xr
from scipy.signal import stft, cwt, morlet2


# ===================== 1. 特征提取函数（保持原样） =====================
def extract_features(time_series, use_morlet=True):
    if use_morlet:
        widths = np.arange(1, 25)
        cwt_result = cwt(time_series, morlet2, widths)
        return np.mean(np.abs(cwt_result), axis=1)
    else:
        f, t, Zxx = stft(time_series, nperseg=min(100, len(time_series)))
        return np.mean(np.abs(Zxx), axis=1)


# ===================== 2. 海拔变化率判断函数（保持原样） =====================
def should_use_morlet(altitude_2d, window_size=3, threshold_percent=25):
    pad = window_size // 2
    padded_alt = np.pad(altitude_2d, pad, mode='edge')
    use_morlet_mask = np.zeros_like(altitude_2d, dtype=bool)

    for i in range(altitude_2d.shape[0]):
        for j in range(altitude_2d.shape[1]):
            window = padded_alt[i:i + window_size, j:j + window_size]
            max_val = np.nanmax(window)
            min_val = np.nanmin(window)
            change = ((max_val - min_val) / (max_val + 1e-6)) * 100
            use_morlet_mask[i, j] = change > threshold_percent

    return use_morlet_mask


# ===================== 3. 主处理函数（核心修改部分） =====================
def process_month(month, input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(input_dir, f"era5_with_altitude_{month:02d}.nc")
    out_path = os.path.join(output_dir, f"features_{month:02d}.nc")

    ds = xr.open_dataset(file_path)

    # 移除冗余维度
    u10 = ds["u10"].squeeze(drop=True)
    v10 = ds["v10"].squeeze(drop=True)
    fdir = ds["fdir"].squeeze(drop=True)
    ssrd = ds["ssrd"].squeeze(drop=True)

    # 提取海拔数据
    altitude = ds["altitude"].isel(valid_time=0).squeeze(drop=True)

    # 生成决策掩码
    use_morlet_mask = should_use_morlet(altitude.values)

    # 初始化特征存储（关键修改）
    features = xr.Dataset(
        data_vars={
            # 每个变量拆分为两个独立变量
            "u10_STFT": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "u10_Morlet": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "v10_STFT": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "v10_Morlet": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "fdir_STFT": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "fdir_Morlet": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "ssrd_STFT": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "ssrd_Morlet": (["latitude", "longitude"], np.full(u10.shape[1:], np.nan)),
            "use_morlet_mask": (["latitude", "longitude"], use_morlet_mask)
        },
        coords={
            "latitude": u10.latitude,
            "longitude": u10.longitude
        }
    )

    # 并行处理每个网格点
    for lat_idx in range(u10.latitude.size):
        for lon_idx in range(u10.longitude.size):
            # 原始时间序列
            u_ts = u10.isel(latitude=lat_idx, longitude=lon_idx).values
            v_ts = v10.isel(latitude=lat_idx, longitude=lon_idx).values
            fdir_ts = fdir.isel(latitude=lat_idx, longitude=lon_idx).values
            ssrd_ts = ssrd.isel(latitude=lat_idx, longitude=lon_idx).values

            # 根据掩码选择特征提取方法
            if use_morlet_mask[lat_idx, lon_idx]:
                # Morlet特征
                features.u10_Morlet[lat_idx, lon_idx] = np.mean(extract_features(u_ts, True))
                features.v10_Morlet[lat_idx, lon_idx] = np.mean(extract_features(v_ts, True))
                features.fdir_Morlet[lat_idx, lon_idx] = np.mean(extract_features(fdir_ts, True))
                features.ssrd_Morlet[lat_idx, lon_idx] = np.mean(extract_features(ssrd_ts, True))
            else:
                # STFT特征
                features.u10_STFT[lat_idx, lon_idx] = np.mean(extract_features(u_ts, False))
                features.v10_STFT[lat_idx, lon_idx] = np.mean(extract_features(v_ts, False))
                features.fdir_STFT[lat_idx, lon_idx] = np.mean(extract_features(fdir_ts, False))
                features.ssrd_STFT[lat_idx, lon_idx] = np.mean(extract_features(ssrd_ts, False))

    # 保存结果
    features.to_netcdf(out_path)
    ds.close()


# ===================== 4. 执行入口 =====================
if __name__ == "__main__":
    input_dir = r"D:\project1\ERA5\altitude"
    output_dir = r"D:\project1\features"
    for month in range(1, 13):
        process_month(month, input_dir, output_dir)
        print(f"Month {month:02d} processed")
