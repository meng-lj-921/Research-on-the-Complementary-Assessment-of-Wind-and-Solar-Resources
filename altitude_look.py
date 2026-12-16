import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import geopandas as gpd
import xarray as xr
import numpy as np
from shapely.geometry import box
import matplotlib.patches as mpatches

# 全局样式设置
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
plt.rcParams['font.serif'] = ['Times New Roman']  # 英文衬线字体
plt.rcParams['font.family'] = ['serif']  # 设置默认字体族为serif
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['text.color'] = 'black'


def plot_altitude_threshold(alt_file, shp_path, city_shp_path, county_shp_path, output_png):
    # ------------------------- 数据读取 -------------------------
    ds = xr.open_dataset(alt_file)
    altitude = ds["altitude"].isel(valid_time=0).squeeze()

    # ------------------------- 变化率计算 -------------------------
    def calculate_change(alt_2d):
        window_size = 3
        pad = window_size // 2
        padded = np.pad(alt_2d, pad, mode='edge')
        change_map = np.zeros_like(alt_2d)

        for i in range(alt_2d.shape[0]):
            for j in range(alt_2d.shape[1]):
                window = padded[i:i + window_size, j:j + window_size]
                max_val = np.nanmax(window)
                min_val = np.nanmin(window)
                change_map[i, j] = ((max_val - min_val) / (max_val + 1e-6)) * 100
        return change_map

    change_rate = calculate_change(altitude.values)
    change_rate = np.clip(change_rate, 0, 60)
    # ------------------------- 地图绘制 -------------------------
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(12, 8), facecolor='white')
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    # 1. 读取地理边界
    guizhou = gpd.read_file(shp_path).to_crs(epsg=4326)
    cities = gpd.read_file(city_shp_path).to_crs(epsg=4326)
    counties = gpd.read_file(county_shp_path).to_crs(epsg=4326)  # 新增县级边界

    # 2. 动态计算绘图范围（含扩展）
    min_lon, min_lat, max_lon, max_lat = guizhou.total_bounds
    pad_lon = (max_lon - min_lon) * 0.05
    pad_lat = (max_lat - min_lat) * 0.05
    ax.set_extent([min_lon - pad_lon, max_lon + pad_lon,
                   min_lat - pad_lat, max_lat + pad_lat], crs=proj)

    # 3. 绘制海拔变化率（抗锯齿优化）
    xx, yy = np.meshgrid(altitude.longitude, altitude.latitude)
    levels = np.linspace(0, 60, 256)
    mesh = ax.contourf(xx, yy, change_rate,
                       levels=levels,
                       cmap='RdYlBu_r',
                       extend='neither',  # 关闭箭头
                       vmax=60,  # 强制最大颜色值
                       transform=proj,
                       antialiased=True)

    # 4. 精准遮罩：仅覆盖省外区域
    # 生成整个绘图范围的矩形
    full_extent = box(min_lon - pad_lon, min_lat - pad_lat,
                      max_lon + pad_lon, max_lat + pad_lat)
    # 计算省外区域（全范围 - 贵州省）
    outside_poly = full_extent.difference(guizhou.geometry.union_all())

    # 添加省外遮罩（白色填充）
    ax.add_geometries([outside_poly], crs=proj,
                      facecolor='white', edgecolor='none',
                      zorder=3)  # 确保在数据层之上、边界线之下

    # 5. 添加边界线（保持原顺序）
    # 县级边界（调整到省界前）
    ax.add_geometries(counties.geometry, crs=proj,
                      edgecolor='lightgray', facecolor='none',
                      linewidth=0.8, linestyle=':', zorder=4)
    # 地级市边界
    ax.add_geometries(cities.geometry, crs=proj,
                      edgecolor='gray', facecolor='none',
                      linewidth=0.8, linestyle='--', zorder=5)
    # 省界（最顶层）
    ax.add_geometries(guizhou.geometry, crs=proj,
                      edgecolor='black', facecolor='none',
                      linewidth=1.0, zorder=6)

    # 6. 添加黑色外框（最顶层）
    border_patch = mpatches.Rectangle(
        (min_lon - pad_lon, min_lat - pad_lat),
        (max_lon - min_lon) + 2 * pad_lon,
        (max_lat - min_lat) + 2 * pad_lat,
        linewidth=2, edgecolor='black', facecolor='none',
        transform=proj, zorder=8
    )
    ax.add_patch(border_patch)

    # 隐藏原始坐标框
    ax.spines['geo'].set_visible(False)

    plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 结果已保存至: {output_png}")


# 使用示例
if __name__ == "__main__":
    altitude_file = r"D:\project1\ERA5\altitude\era5_with_altitude_01.nc"
    guizhou_shp = r"D:\project1\贵州省\贵州省.shp"
    city_shp = r"D:\project1\贵州省\贵州省_市.shp"
    county_shp = r"D:\project1\贵州省\贵州省_县.shp"  # 新增县界文件路径
    output_file = r"D:\project1\visualization\altitude3.png"
    plot_altitude_threshold(altitude_file, guizhou_shp, city_shp, county_shp, output_file)