import xarray as xr
import numpy as np
import pandas as pd
import os

# ====== 输入：你的ERA5月文件目录 ======
era_dir = r"E:\project1\ERA5_100u100v2mTsp"
months = ["10", "11", "12"]
paths = [os.path.join(era_dir, f"ERA5_2024_{m}.nc") for m in months]

# ====== 输出目录 ======
out_dir = r"E:\project1\era5_for_power_final"
os.makedirs(out_dir, exist_ok=True)

# ====== 预测时间范围（UTC） ======
t_start = pd.Timestamp("2024-10-19 10:00:00", tz="UTC")
t_end   = pd.Timestamp("2024-12-31 11:00:00", tz="UTC")

# ====== 空间范围（你网格就是这个） ======
lat_min, lat_max = 24.0, 30.0
lon_min, lon_max = 103.0, 110.0

need_vars = ["t2m", "u100", "v100", "sp"]

def open_one(path):
    ds = xr.open_dataset(path)
    # 兼容 time/valid_time 命名
    if "valid_time" not in ds.dims and "time" in ds.dims:
        ds = ds.rename({"time": "valid_time"})
    return ds

# 1) 逐月读取并裁剪空间
subs = []
for p in paths:
    ds = open_one(p)

    # 空间裁剪：处理纬度递增/递减
    lat = ds["latitude"]
    if float(lat[0]) > float(lat[-1]):
        ds = ds.sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max))
    else:
        ds = ds.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))

    subs.append(ds[need_vars])

# 2) 拼接时间
ds_all = xr.concat(subs, dim="valid_time")

# 3) 裁剪时间
ds_all = ds_all.sel(valid_time=slice(t_start.to_datetime64(), t_end.to_datetime64()))

# 4) 基本检查
print("Final time range in file (first/last):",
      ds_all["valid_time"].values[0], "to", ds_all["valid_time"].values[-1])
print("Final shapes:")
for v in need_vars:
    arr = ds_all[v].values
    print(v, arr.shape, "min/max:", float(np.nanmin(arr)), float(np.nanmax(arr)))

# 5) 强制检查长度应该是1754
T = ds_all.sizes["valid_time"]
if T != 1754:
    print(f"⚠️ WARNING: expected 1754 hours, but got {T}. Check time slicing!")
else:
    print("✅ Time length matches 1754.")

# 6) 保存为最终 npy（float32）
for v in need_vars:
    arr = ds_all[v].values.astype(np.float32)  # (T,25,29)
    np.save(os.path.join(out_dir, f"{v}.npy"), arr)
    print(f"Saved: {os.path.join(out_dir, v+'.npy')}")
