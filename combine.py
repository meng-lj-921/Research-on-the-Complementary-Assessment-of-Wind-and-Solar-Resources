import xarray as xr
import numpy as np
import os
import glob
from datetime import datetime
import re
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="xarray")

# ======================== 配置参数 ========================
input_dir = "D:\\project1\\prediction"  # 预测数据目录
zenith_dir = "D:\\project1\\solar_zenith"  # 天顶角数据目录（文件名格式：solar_zenith_YYYYMM_interpolated.nc）
output_file = "D:\\project1\\annual_combined_2023.nc"  # 输出文件


# ======================== 核心函数 ========================
def parse_filename_time(filename):
    """从预测文件名解析时间（示例文件名：pred_2023-06-15_06.nc）"""
    filename_base = os.path.basename(filename)  # 修正：os.path.basename
    time_str = re.search(r"pred_(\d{4}-\d{2}-\d{2}_\d{2})\.nc", filename_base).group(1)
    return datetime.strptime(time_str, "%Y-%m-%d_%H")


def load_solar_zenith(zenith_dir, time):
    """加载对应月份的天顶角数据（忽略年份）"""
    month = time.month
    year_month = f"2001{month:02d}"
    zenith_file = os.path.join(zenith_dir, f"solar_zenith_{year_month}_interpolated.nc")

    if not os.path.exists(zenith_file):
        raise FileNotFoundError(f"缺少天顶角文件: {zenith_file}")

    zenith_ds = xr.open_dataset(zenith_file)
    required_dims = ['day', 'hour', 'lat', 'lon']
    if not all(dim in zenith_ds.dims for dim in required_dims):
        raise ValueError(f"天顶角文件维度错误，应为 {required_dims}")
    print(f"天顶角数据的经度范围: {zenith_ds.lon.min()} 到 {zenith_ds.lon.max()}")
    print(f"天顶角数据的纬度范围: {zenith_ds.lat.min()} 到 {zenith_ds.lat.max()}")

    return zenith_ds


def regrid_zenith(zenith_data, target_lon, target_lat):
    """二维网格插值（处理经纬度不匹配）"""
    # 检查天顶角数据是否覆盖预测范围
    if (zenith_data.lon.min() > np.min(target_lon) or
        zenith_data.lon.max() < np.max(target_lon) or
        zenith_data.lat.min() > np.min(target_lat) or
        zenith_data.lat.max() < np.max(target_lat)):
        raise ValueError(f"天顶角数据范围不足：无法覆盖预测数据范围 lon({target_lon.min():.2f}~{target_lon.max():.2f}), lat({target_lat.min():.2f}~{target_lat.max():.2f})")

    # 生成二维网格
    target_lon_2d, target_lat_2d = np.meshgrid(target_lon, target_lat)

    # 插值
    interpolated = zenith_data.interp(
        lat=xr.DataArray(target_lat_2d.ravel(), dims="points"),
        lon=xr.DataArray(target_lon_2d.ravel(), dims="points"),
        method="nearest"
    )

    return interpolated.values.reshape(target_lat.shape[0], target_lon.shape[0])



def calculate_direct_radiation(swdown, zenith_angle):
    """计算直接辐射并处理无效值"""
    zenith_angle = xr.DataArray(zenith_angle)  # 确保是 xarray.DataArray 类型
    zenith_filled = zenith_angle.where((zenith_angle > 0) & (~np.isnan(zenith_angle)), 45)
    zenith_rad = np.deg2rad(zenith_filled)
    direct_rad = swdown * np.cos(zenith_rad)
    return xr.where(direct_rad < 0, 0, direct_rad)



def process_year_data(input_dir, output_file, zenith_dir):
    """处理全年数据生成综合指标"""
    speed_sum = power_sum = shear_sum = 0
    u_sum = u_sq_sum = v_sum = v_sq_sum = 0
    total_rad_sum = direct_rad_sum = 0
    sunshine_hours = {}
    grid_initialized = False
    lat = lon = None


    for filename in sorted(glob.glob(os.path.join(input_dir, 'pred_*.nc'))):
        current_time = parse_filename_time(filename)
        print(f"处理文件: {filename} | 时间: {current_time}")

        with xr.open_dataset(filename) as ds:
            if not grid_initialized:
                lat = ds.lat.values
                lon = ds.lon.values
                grid_shape = (len(lat), len(lon))
                speed_sum = np.zeros(grid_shape, dtype=np.float32)
                power_sum = np.zeros_like(speed_sum)
                shear_sum = np.zeros_like(speed_sum)
                u_sum = np.zeros_like(speed_sum)
                u_sq_sum = np.zeros_like(speed_sum)
                v_sum = np.zeros_like(speed_sum)
                v_sq_sum = np.zeros_like(speed_sum)
                total_rad_sum = np.zeros_like(speed_sum)
                direct_rad_sum = np.zeros_like(speed_sum)
                grid_initialized = True

            u = ds.U10.values.astype(np.float32)
            v = ds.V10.values.astype(np.float32)
            wind_speed = np.sqrt(u ** 2 + v ** 2)
            speed_sum += wind_speed
            power_sum += 0.5 * 1.225 * wind_speed ** 3
            shear_sum += wind_speed / 10

            u_sum += u
            u_sq_sum += u ** 2
            v_sum += v
            v_sq_sum += v ** 2

            swdown = ds.SWDOWN.values.astype(np.float32)
            total_rad_sum += swdown

            zenith_ds = load_solar_zenith(zenith_dir, current_time)
            zenith_angle = zenith_ds.sel(
                day=np.datetime64(current_time.replace(hour=0, minute=0, second=0, microsecond=0)),
                hour=current_time.hour,
                method="nearest"
            )['solar_zenith']

            zenith_regrid = regrid_zenith(zenith_angle, lon, lat)
            direct_rad = calculate_direct_radiation(swdown, zenith_regrid)
            direct_rad_sum += direct_rad

            date_str = current_time.strftime("%Y-%m-%d")
            if date_str not in sunshine_hours:
                sunshine_hours[date_str] = np.zeros(grid_shape, dtype=np.uint8)
            sunshine_hours[date_str] += (direct_rad > 50).astype(np.uint8)

    file_count = len(glob.glob(os.path.join(input_dir, 'pred_*.nc')))
    annual_ds = xr.Dataset(
        {
            "wind_speed": (["lat", "lon"], speed_sum / file_count),
            "wind_power": (["lat", "lon"], power_sum / file_count),
            "shear": (["lat", "lon"], shear_sum / file_count),
            "turbulence": (["lat", "lon"],
                           np.sqrt((u_sq_sum / file_count - (u_sum / file_count) ** 2 +
                                    v_sq_sum / file_count - (v_sum / file_count) ** 2)) /
                           (np.sqrt((u_sum / file_count) ** 2 + (v_sum / file_count) ** 2) + 1e-6) * 100),
            "total_radiation": (["lat", "lon"], total_rad_sum / file_count),
            "direct_radiation": (["lat", "lon"], direct_rad_sum / file_count),
            "diffuse_radiation": (["lat", "lon"],
                                  (total_rad_sum - direct_rad_sum) / file_count),
            "sunshine_hours": (["lat", "lon"],
                               np.sum(list(sunshine_hours.values()), axis=0) * 365 / len(sunshine_hours))
        },
        coords={"lat": lat, "lon": lon}
    )

    annual_ds.wind_speed.attrs = {"units": "m/s", "long_name": "Annual Mean Wind Speed at 10m"}
    annual_ds.wind_power.attrs = {"units": "W/m²", "long_name": "Wind Power Density"}
    annual_ds.turbulence.attrs = {"units": "%", "long_name": "Turbulence Intensity"}
    annual_ds.shear.attrs = {"units": "dimensionless", "long_name": "Wind Shear Exponent"}
    annual_ds.total_radiation.attrs = {"units": "W/m²", "long_name": "Total Solar Radiation"}
    annual_ds.direct_radiation.attrs = {"units": "W/m²", "long_name": "Direct Solar Radiation"}
    annual_ds.diffuse_radiation.attrs = {"units": "W/m²", "long_name": "Diffuse Solar Radiation"}
    annual_ds.sunshine_hours.attrs = {"units": "hours/year", "long_name": "Annual Sunshine Hours"}

    encoding = {var: {"zlib": True, "complevel": 5} for var in annual_ds.data_vars}
    annual_ds.to_netcdf(output_file, encoding=encoding)
    print(f"成功生成年度综合文件: {output_file}")


if __name__ == "__main__":
    process_year_data(input_dir, output_file, zenith_dir)
