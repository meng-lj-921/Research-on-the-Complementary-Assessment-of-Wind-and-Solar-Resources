import os
import xarray as xr
import rioxarray as rxr
import numpy as np
from rasterio.enums import Resampling

# 配置路径
ERA5_BASE_DIR = "D:/project1/ERA5"  # ERA5数据根目录
DEM_PATH = "D:/project1/DEM/output_dem_fixed.tif"  # DEM数据路径
OUTPUT_DIR = "D:/project1/ERA5/Processed"  # 处理后的数据保存路径


def check_permissions(path):
    """权限检查函数"""
    if not os.access(path, os.R_OK):
        print(f"权限不足: {path}")
        return False
    return True


def load_era5_data(month_dir):
    """加载ERA5数据（修复路径构造）"""
    try:
        # 检查目录权限
        if not check_permissions(month_dir):
            return None

        # 获取目录内所有.nc文件（假设数据文件在月份目录内）
        nc_files = [os.path.join(month_dir, f)
                    for f in os.listdir(month_dir)
                    if f.endswith(".nc")]

        if not nc_files:
            print(f"目录中未找到NetCDF文件: {month_dir}")
            return None

        # 检查第一个文件的读取权限
        if not check_permissions(nc_files[0]):
            return None

        return xr.open_mfdataset(nc_files, combine="by_coords")

    except Exception as e:
        print(f"加载ERA5数据失败: {e}")
        return None


def load_dem_data(dem_path):
    """加载DEM数据"""
    try:
        dem = rxr.open_rasterio(dem_path).squeeze().drop_vars("band", errors='ignore')

        # 如果没有定义CRS，设置为EPSG:4326（可以根据需要设置其他CRS）
        if not dem.rio.crs:
            print("DEM数据缺少CRS，强制设置为EPSG:4326")
            dem = dem.rio.write_crs("EPSG:4326", inplace=True)

        return dem
    except Exception as e:
        print(f"加载DEM数据失败: {e}")
        return None


def add_dem_to_era5(era5_ds, dem_data):
    """将DEM海拔数据加入到ERA5数据中"""
    try:
        # 确保ERA5数据有有效的CRS，如果没有，则设置
        if not era5_ds.rio.crs:
            print("ERA5数据缺少CRS，强制设置为EPSG:4326")
            era5_ds = era5_ds.rio.write_crs("EPSG:4326", inplace=True)

        # 确保DEM和ERA5的经纬度对齐
        dem_data = dem_data.rio.reproject_match(era5_ds, resampling=Resampling.bilinear)

        # 使用ERA5的valid_time作为时间维度来添加DEM海拔数据
        era5_ds['height'] = (('valid_time', 'latitude', 'longitude'),
                             np.repeat(dem_data.values[np.newaxis, :, :], era5_ds.dims['valid_time'], axis=0))

        return era5_ds
    except Exception as e:
        print(f"将DEM数据添加到ERA5时失败: {e}")
        return None


def save_combined_data(era5_ds, month):
    """保存合并后的数据"""
    try:
        output_path = os.path.join(OUTPUT_DIR, f"era5_with_dem_{month:02d}.nc")
        era5_ds.to_netcdf(output_path)
        print(f"保存成功: {output_path}")
    except Exception as e:
        print(f"保存数据时失败: {e}")


def process_month(month):
    """处理每个月的数据"""
    print(f"处理月份 {month:02d}")

    # 获取ERA5数据文件夹路径
    month_dir = os.path.join(ERA5_BASE_DIR, f"{month:02d}")

    # 加载ERA5数据
    era5_ds = load_era5_data(month_dir)
    if era5_ds is None:
        return

    # 加载DEM数据
    dem_data = load_dem_data(DEM_PATH)
    if dem_data is None:
        return

    # 将DEM海拔数据添加到ERA5数据中
    combined_era5 = add_dem_to_era5(era5_ds, dem_data)
    if combined_era5 is None:
        return

    # 保存合并后的数据
    save_combined_data(combined_era5, month)


def main():
    """主程序"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 处理1月到12月的数据
    for month in range(1, 13):
        process_month(month)


if __name__ == "__main__":
    main()
