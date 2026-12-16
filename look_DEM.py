import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import geopandas as gpd
import rasterio
import numpy as np
from shapely.geometry import box
import matplotlib.patches as mpatches
from rasterio.plot import show
from rasterio.mask import mask

# 全局样式设置
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
plt.rcParams['font.serif'] = ['Times New Roman']  # 英文衬线字体
plt.rcParams['font.family'] = ['serif']  # 设置默认字体族为serif
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['text.color'] = 'black'


def plot_dem_visualization(dem_file, shp_path, city_shp_path, county_shp_path, output_file):
    # ------------------------- 数据读取 -------------------------
    # 读取DEM数据
    with rasterio.open(dem_file) as src:
        dem_data = src.read(1)  # 读取第一个波段
        dem_transform = src.transform
        dem_crs = src.crs

        # 获取地理范围
        left, bottom, right, top = src.bounds
        height, width = dem_data.shape

        # 生成坐标网格
        lons = np.linspace(left, right, width)
        lats = np.linspace(top, bottom, height)  # 纬度从上到下
        lons_grid, lats_grid = np.meshgrid(lons, lats)

    # 处理无效值
    if src.nodata is not None:
        dem_data = np.where(dem_data == src.nodata, np.nan, dem_data)

    print(f"📊 DEM数据维度: {dem_data.shape}")
    print(f"📊 坐标网格维度: lons_grid{lons_grid.shape}, lats_grid{lats_grid.shape}")
    print(f"📊 地理范围: 经度[{left:.4f}, {right:.4f}], 纬度[{bottom:.4f}, {top:.4f}]")

    # ------------------------- 地图绘制 -------------------------
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(12, 8), facecolor='white')
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    # 1. 读取地理边界
    guizhou = gpd.read_file(shp_path).to_crs(epsg=4326)
    cities = gpd.read_file(city_shp_path).to_crs(epsg=4326)
    counties = gpd.read_file(county_shp_path).to_crs(epsg=4326)

    # 2. 动态计算绘图范围（含扩展）
    min_lon, min_lat, max_lon, max_lat = guizhou.total_bounds
    pad_lon = (max_lon - min_lon) * 0.05
    pad_lat = (max_lat - min_lat) * 0.05
    ax.set_extent([min_lon - pad_lon, max_lon + pad_lon,
                   min_lat - pad_lat, max_lat + pad_lat], crs=proj)

    # 3. 绘制DEM数据（使用地形配色方案）
    # 计算海拔范围用于配色
    valid_elevations = dem_data[~np.isnan(dem_data)]
    min_elev = np.percentile(valid_elevations, 2)  # 使用2%和98%分位数避免极值影响
    max_elev = np.percentile(valid_elevations, 98)

    levels = np.linspace(min_elev, max_elev, 256)
    mesh = ax.contourf(lons_grid, lats_grid, dem_data,
                       levels=levels,
                       cmap='terrain',  # 地形专用配色方案
                       extend='both',
                       transform=proj,
                       antialiased=True)

    # 4. 精准遮罩：仅覆盖省外区域
    full_extent = box(min_lon - pad_lon, min_lat - pad_lat,
                      max_lon + pad_lon, max_lat + pad_lat)
    outside_poly = full_extent.difference(guizhou.geometry.union_all())

    # 添加省外遮罩（白色填充）
    ax.add_geometries([outside_poly], crs=proj,
                      facecolor='white', edgecolor='none',
                      zorder=3)

    # 5. 添加边界线
    # 县级边界
    ax.add_geometries(counties.geometry, crs=proj,
                      edgecolor='lightgray', facecolor='none',
                      linewidth=0.6, linestyle=':', zorder=4, alpha=0.7)
    # 地级市边界
    ax.add_geometries(cities.geometry, crs=proj,
                      edgecolor='gray', facecolor='none',
                      linewidth=0.8, linestyle='--', zorder=5, alpha=0.8)
    # 省界（最顶层）
    ax.add_geometries(guizhou.geometry, crs=proj,
                      edgecolor='black', facecolor='none',
                      linewidth=1.2, zorder=6)

    # 6. 添加黑色外框
    border_patch = mpatches.Rectangle(
        (min_lon - pad_lon, min_lat - pad_lat),
        (max_lon - min_lon) + 2 * pad_lon,
        (max_lat - min_lat) + 2 * pad_lat,
        linewidth=2, edgecolor='black', facecolor='none',
        transform=proj, zorder=8
    )
    ax.add_patch(border_patch)

    # ------------------------- 图形修饰 -------------------------




    # 隐藏原始坐标框
    ax.spines['geo'].set_visible(False)

    # 保存为高质量PNG格式
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ DEM可视化结果已保存至: {output_file}")
    print(f"📊 海拔范围: {min_elev:.1f}m - {max_elev:.1f}m")


# 使用示例
if __name__ == "__main__":
    dem_file = r"D:\project1\DEM\output_dem_strict_res.tif"
    guizhou_shp = r"D:\project1\贵州省\贵州省.shp"
    city_shp = r"D:\project1\贵州省\贵州省_市.shp"
    county_shp = r"D:\project1\贵州省\贵州省_县.shp"
    output_file = r"D:\project1\visualization\guizhou_dem.png"

    plot_dem_visualization(dem_file, guizhou_shp, city_shp, county_shp, output_file)