import xarray as xr
import numpy as np
import pandas as pd
import os

# ====== 你需要改这里：nc文件路径（包含 t2m/u100/v100/sp 的那个）======
nc_path = r"E:\project1\ERA5_100u100v2mTsp\ERA5_2024_10.nc"  # 先用10月的试试
# 如果你的变量分散在多个文件/月份，下面我会教你拼接

# 预测时间范围（UTC）
t_start = pd.Timestamp("2024-10-19 10:00:00", tz="UTC")
t_end   = pd.Timestamp("2024-12-31 11:00:00", tz="UTC")

# 目标网格范围（与你lat/lon grid一致）
lat_min, lat_max = 24.0, 30.0
lon_min, lon_max = 103.0, 110.0

out_dir = r"E:\project1\era5_for_power"
os.makedirs(out_dir, exist_ok=True)

def open_and_standardize(ds: xr.Dataset) -> xr.Dataset:
    # 确保时间维度叫 valid_time（你的文件里就是这个）
    if "valid_time" not in ds.dims and "time" in ds.dims:
        ds = ds.rename({"time": "valid_time"})
    return ds

ds = xr.open_dataset(nc_path)
ds = open_and_standardize(ds)

print("Dataset variables:", list(ds.data_vars))
print("Time dim:", ds["valid_time"].values[0], "to", ds["valid_time"].values[-1])
print("Lat shape/range:", ds["latitude"].shape, float(ds["latitude"].min()), float(ds["latitude"].max()))
print("Lon shape/range:", ds["longitude"].shape, float(ds["longitude"].min()), float(ds["longitude"].max()))

# 裁剪空间
ds_sub = ds.sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max)) \
          if (ds["latitude"][0] > ds["latitude"][-1]) else \
          ds.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))

# 裁剪时间
ds_sub = ds_sub.sel(valid_time=slice(t_start.to_datetime64(), t_end.to_datetime64()))

print("After slice shapes:")
print("valid_time:", ds_sub.dims.get("valid_time", None))
print("latitude:", ds_sub.dims.get("latitude", None), "longitude:", ds_sub.dims.get("longitude", None))

# 需要的变量（存在则提取）
need_vars = ["t2m", "u100", "v100", "sp"]
for v in need_vars:
    if v not in ds_sub.data_vars:
        print(f"⚠️ Missing variable in this file: {v}")

# 先保存这个文件里有的变量
for v in need_vars:
    if v in ds_sub.data_vars:
        arr = ds_sub[v].values  # (T, lat, lon)
        np.save(os.path.join(out_dir, f"{v}_part.npy"), arr.astype(np.float32))
        print(f"Saved {v}_part.npy shape={arr.shape}, min={np.nanmin(arr):.3f}, max={np.nanmax(arr):.3f}")
