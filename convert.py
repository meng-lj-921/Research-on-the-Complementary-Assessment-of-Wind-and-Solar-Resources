import xarray as xr
import numpy as np
import os
from scipy.interpolate import griddata

# 设置输入和输出目录
input_dir = 'D:\\project1\\wrf_3km'
output_dir = 'D:\\project1\\convert'

# 目标经纬度范围
lon_target = np.arange(103.4, 110.3, 0.1)
lat_target = np.arange(24.4, 29.5, 0.1)
lon_target_grid, lat_target_grid = np.meshgrid(lon_target, lat_target)

# 定义插值方法
method = 'nearest'

# 循环处理所有数据文件（假设文件名格式类似：wrfout_d02_2002-01-01_00.nc）
for file_name in os.listdir(input_dir):
    if file_name.endswith('.nc'):  # 只处理.nc文件
        input_file = os.path.join(input_dir, file_name)

        # 加载数据
        ds = xr.open_dataset(input_file)

        # 提取变量 U10, V10, SWDOWN
        u10 = ds['U10'].data
        v10 = ds['V10'].data
        swdown = ds['SWDOWN'].data

        # 获取经纬度数据
        XLONG = ds['XLONG'].data
        XLAT = ds['XLAT'].data

        # 将经纬度数据展平
        x = XLONG.flatten()
        y = XLAT.flatten()

        # 定义插值并将数据转换到目标网格
        u10_target = griddata((x, y), u10.flatten(), (lon_target_grid, lat_target_grid), method=method)
        v10_target = griddata((x, y), v10.flatten(), (lon_target_grid, lat_target_grid), method=method)
        swdown_target = griddata((x, y), swdown.flatten(), (lon_target_grid, lat_target_grid), method=method)

        # 将插值结果存储为 xarray.DataArray
        u10_data = xr.DataArray(u10_target, dims=["lat", "lon"], coords={"lat": lat_target, "lon": lon_target},
                                name="U10")
        v10_data = xr.DataArray(v10_target, dims=["lat", "lon"], coords={"lat": lat_target, "lon": lon_target},
                                name="V10")
        swdown_data = xr.DataArray(swdown_target, dims=["lat", "lon"], coords={"lat": lat_target, "lon": lon_target},
                                   name="SWDOWN")

        # 构建输出文件路径（与原文件名相同，但保存在输出文件夹）
        output_file = os.path.join(output_dir, file_name)

        # 创建一个新的数据集（保存多个变量）
        new_ds = xr.Dataset({
            "U10": u10_data,
            "V10": v10_data,
            "SWDOWN": swdown_data
        })

        # 保存为 NetCDF 文件
        new_ds.to_netcdf(output_file)

        # 输出处理完毕的信息
        print(f"{file_name} 数据已转换完毕，并保存为 {output_file}")
