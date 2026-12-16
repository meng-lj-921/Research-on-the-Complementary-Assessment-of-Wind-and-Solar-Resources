import xarray as xr
import numpy as np
import pandas as pd
import os

era_accum_dir = r"E:\project1\ERA5"
months = ["10", "11", "12"]
paths = [os.path.join(era_accum_dir, m, "data_stream-oper_stepType-accum.nc") for m in months]

out_path = r"E:\project1\era5_for_power_final\ssrd_true.npy"

# 预测时段（UTC）
t_start = pd.Timestamp("2024-10-19 10:00:00", tz="UTC")
t_end   = pd.Timestamp("2024-12-31 11:00:00", tz="UTC")

# 空间范围（与你网格一致）
lat_min, lat_max = 24.0, 30.0
lon_min, lon_max = 103.0, 110.0

def open_one(path):
    ds = xr.open_dataset(path)
    # 兼容 time/valid_time
    if "valid_time" not in ds.dims and "time" in ds.dims:
        ds = ds.rename({"time": "valid_time"})
    return ds

subs = []
for p in paths:
    ds = open_one(p)

    # 裁剪空间（处理纬度递增/递减）
    lat = ds["latitude"]
    if float(lat[0]) > float(lat[-1]):
        ds = ds.sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max))
    else:
        ds = ds.sel(latitude=slice(lat_min, lat_max), longitude=slice(lon_min, lon_max))

    # 只取 ssrd
    subs.append(ds[["ssrd"]])

ds_all = xr.concat(subs, dim="valid_time").sortby("valid_time")

# ssrd 是累计量（J/m^2），做差分得到每小时平均通量（W/m^2）
ssrd_acc = ds_all["ssrd"]  # (T_acc,25,29)

# 差分：flux[t] 对应时间戳 valid_time[t]（与你预处理保持一致）
ssrd_flux = (ssrd_acc.diff("valid_time") / 3600.0)  # (T_acc-1,25,29)
ssrd_flux = ssrd_flux.assign_coords(valid_time=ds_all["valid_time"].isel(valid_time=slice(1, None)))
ssrd_flux = ssrd_flux.clip(min=0.0)

# 裁剪时间到预测时段
ssrd_flux = ssrd_flux.sel(valid_time=slice(t_start.to_datetime64(), t_end.to_datetime64()))

arr = ssrd_flux.values.astype(np.float32)  # (1754,25,29)

print("ssrd_flux time range:", ssrd_flux["valid_time"].values[0], "to", ssrd_flux["valid_time"].values[-1])
print("ssrd_true shape:", arr.shape, "min/max:", float(np.nanmin(arr)), float(np.nanmax(arr)))

if arr.shape[0] != 1754:
    print("⚠️ WARNING: expected 1754, got", arr.shape[0])

np.save(out_path, arr)
print("Saved:", out_path)
