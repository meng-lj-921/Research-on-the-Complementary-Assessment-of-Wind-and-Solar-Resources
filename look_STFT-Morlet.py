import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import geopandas as gpd
import xarray as xr
import numpy as np
from shapely.geometry import box
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec

# 全局样式设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.family'] = ['serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['text.color'] = 'black'


def visualize_single_month_features(features_dir, month, variable, shp_path, output_file):
    """
    可视化单个月份的STFT和Morlet特征对比

    Parameters:
    - features_dir: 特征文件目录
    - month: 月份 (1-12)
    - variable: 变量名 ('u10', 'v10', 'fdir', 'ssrd')
    - shp_path: 省界文件路径
    - output_file: 输出文件路径
    """
    # 读取特征数据
    feature_file = f"{features_dir}/features_{month:02d}.nc"
    ds = xr.open_dataset(feature_file)

    # 读取地理边界
    guizhou = gpd.read_file(shp_path).to_crs(epsg=4326)

    # 提取数据
    stft_data = ds[f"{variable}_STFT"].values
    morlet_data = ds[f"{variable}_Morlet"].values
    mask = ds["use_morlet_mask"].values
    lons = ds.longitude.values
    lats = ds.latitude.values

    # 创建子图布局
    fig = plt.figure(figsize=(18, 6), facecolor='white')
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05], hspace=0.3)

    proj = ccrs.PlateCarree()

    # 计算地理范围
    min_lon, min_lat, max_lon, max_lat = guizhou.total_bounds
    pad_lon = (max_lon - min_lon) * 0.05
    pad_lat = (max_lat - min_lat) * 0.05
    extent = [min_lon - pad_lon, max_lon + pad_lon, min_lat - pad_lat, max_lat + pad_lat]

    # 生成省外遮罩
    full_extent = box(extent[0], extent[2], extent[1], extent[3])
    outside_poly = full_extent.difference(guizhou.geometry.union_all())

    # 1. STFT特征图
    ax1 = fig.add_subplot(gs[0], projection=proj)
    ax1.set_extent(extent, crs=proj)

    # 只显示STFT区域的数据
    stft_masked = np.where(~mask, stft_data, np.nan)
    valid_stft = stft_masked[~np.isnan(stft_masked)]

    if len(valid_stft) > 0:
        vmin_stft, vmax_stft = np.percentile(valid_stft, [5, 95])
        mesh1 = ax1.contourf(lons, lats, stft_masked, levels=50,
                             cmap='viridis', vmin=vmin_stft, vmax=vmax_stft,
                             transform=proj, extend='both')

    # 添加省外遮罩和边界
    ax1.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax1.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax1.set_title(f'STFT Features - {variable.upper()}\nMonth {month:02d}', fontsize=12, pad=10)

    # 2. Morlet特征图
    ax2 = fig.add_subplot(gs[1], projection=proj)
    ax2.set_extent(extent, crs=proj)

    # 只显示Morlet区域的数据
    morlet_masked = np.where(mask, morlet_data, np.nan)
    valid_morlet = morlet_masked[~np.isnan(morlet_masked)]

    if len(valid_morlet) > 0:
        vmin_morlet, vmax_morlet = np.percentile(valid_morlet, [5, 95])
        mesh2 = ax2.contourf(lons, lats, morlet_masked, levels=50,
                             cmap='plasma', vmin=vmin_morlet, vmax=vmax_morlet,
                             transform=proj, extend='both')

    # 添加省外遮罩和边界
    ax2.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax2.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax2.set_title(f'Morlet Features - {variable.upper()}\nMonth {month:02d}', fontsize=12, pad=10)

    # 3. 地形掩码图
    ax3 = fig.add_subplot(gs[2], projection=proj)
    ax3.set_extent(extent, crs=proj)

    # 创建掩码可视化
    mask_colors = ['lightblue', 'orange']  # STFT=蓝色, Morlet=橙色
    mask_cmap = ListedColormap(mask_colors)
    mesh3 = ax3.contourf(lons, lats, mask.astype(int), levels=[0, 0.5, 1],
                         cmap=mask_cmap, transform=proj)

    # 添加省外遮罩和边界
    ax3.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax3.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax3.set_title('Method Selection\n(Blue=STFT, Orange=Morlet)', fontsize=12, pad=10)

    # 4. 共享颜色条
    cbar_ax = fig.add_subplot(gs[3])
    if len(valid_stft) > 0 and len(valid_morlet) > 0:
        # 使用统一的范围
        global_min = min(vmin_stft, vmin_morlet)
        global_max = max(vmax_stft, vmax_morlet)

        # 重新绘制第一个图的颜色条
        sm = plt.cm.ScalarMappable(cmap='viridis',
                                   norm=plt.Normalize(vmin=global_min, vmax=global_max))
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=cbar_ax, label=f'{variable.upper()} Feature Values')

    # 隐藏地理框架
    for ax in [ax1, ax2, ax3]:
        ax.spines['geo'].set_visible(False)

    plt.suptitle(f'Feature Extraction Comparison: {variable.upper()} (Month {month:02d})',
                 fontsize=16, y=0.95)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # 统计信息
    stft_count = np.sum(~mask)
    morlet_count = np.sum(mask)
    total_count = mask.size

    print(f"✅ {variable.upper()} Month {month:02d} 可视化完成")
    print(f"📊 STFT区域: {stft_count} 像素 ({stft_count / total_count * 100:.1f}%)")
    print(f"📊 Morlet区域: {morlet_count} 像素 ({morlet_count / total_count * 100:.1f}%)")
    print(f"💾 保存至: {output_file}")


def visualize_annual_average_features(features_dir, variable, shp_path, output_file):
    """
    可视化全年平均特征

    Parameters:
    - features_dir: 特征文件目录
    - variable: 变量名 ('u10', 'v10', 'fdir', 'ssrd')
    - shp_path: 省界文件路径
    - output_file: 输出文件路径
    """
    # 读取全年数据并计算平均值
    stft_annual = []
    morlet_annual = []

    for month in range(1, 13):
        feature_file = f"{features_dir}/features_{month:02d}.nc"
        ds = xr.open_dataset(feature_file)
        stft_annual.append(ds[f"{variable}_STFT"].values)
        morlet_annual.append(ds[f"{variable}_Morlet"].values)
        if month == 1:  # 获取坐标和掩码
            lons = ds.longitude.values
            lats = ds.latitude.values
            mask = ds["use_morlet_mask"].values
        ds.close()

    # 计算年平均（忽略NaN值）
    stft_mean = np.nanmean(stft_annual, axis=0)
    morlet_mean = np.nanmean(morlet_annual, axis=0)

    # 读取地理边界
    guizhou = gpd.read_file(shp_path).to_crs(epsg=4326)

    # 创建图形
    fig = plt.figure(figsize=(15, 5), facecolor='white')
    proj = ccrs.PlateCarree()

    # 计算范围
    min_lon, min_lat, max_lon, max_lat = guizhou.total_bounds
    pad_lon = (max_lon - min_lon) * 0.05
    pad_lat = (max_lat - min_lat) * 0.05
    extent = [min_lon - pad_lon, max_lon + pad_lon, min_lat - pad_lat, max_lat + pad_lat]

    # 省外遮罩
    full_extent = box(extent[0], extent[2], extent[1], extent[3])
    outside_poly = full_extent.difference(guizhou.geometry.union_all())

    # STFT年平均
    ax1 = fig.add_subplot(1, 3, 1, projection=proj)
    ax1.set_extent(extent, crs=proj)
    stft_masked = np.where(~mask, stft_mean, np.nan)
    valid_stft = stft_masked[~np.isnan(stft_masked)]

    if len(valid_stft) > 0:
        vmin_stft, vmax_stft = np.percentile(valid_stft, [5, 95])
        mesh1 = ax1.contourf(lons, lats, stft_masked, levels=50,
                             cmap='viridis', vmin=vmin_stft, vmax=vmax_stft,
                             transform=proj, extend='both')
        plt.colorbar(mesh1, ax=ax1, shrink=0.8, label='STFT Feature')

    ax1.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax1.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax1.set_title(f'Annual Mean STFT\n{variable.upper()}', fontsize=12)
    ax1.spines['geo'].set_visible(False)

    # Morlet年平均
    ax2 = fig.add_subplot(1, 3, 2, projection=proj)
    ax2.set_extent(extent, crs=proj)
    morlet_masked = np.where(mask, morlet_mean, np.nan)
    valid_morlet = morlet_masked[~np.isnan(morlet_masked)]

    if len(valid_morlet) > 0:
        vmin_morlet, vmax_morlet = np.percentile(valid_morlet, [5, 95])
        mesh2 = ax2.contourf(lons, lats, morlet_masked, levels=50,
                             cmap='plasma', vmin=vmin_morlet, vmax=vmax_morlet,
                             transform=proj, extend='both')
        plt.colorbar(mesh2, ax=ax2, shrink=0.8, label='Morlet Feature')

    ax2.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax2.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax2.set_title(f'Annual Mean Morlet\n{variable.upper()}', fontsize=12)
    ax2.spines['geo'].set_visible(False)

    # 方法选择图
    ax3 = fig.add_subplot(1, 3, 3, projection=proj)
    ax3.set_extent(extent, crs=proj)
    mask_colors = ['lightblue', 'orange']
    mask_cmap = ListedColormap(mask_colors)
    mesh3 = ax3.contourf(lons, lats, mask.astype(int), levels=[0, 0.5, 1],
                         cmap=mask_cmap, transform=proj)

    ax3.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
    ax3.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=1.0, zorder=4)
    ax3.set_title('Method Distribution\n(Blue=STFT, Orange=Morlet)', fontsize=12)
    ax3.spines['geo'].set_visible(False)

    plt.suptitle(f'Annual Average Feature Analysis: {variable.upper()}', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"✅ {variable.upper()} 年平均特征可视化完成")
    print(f"💾 保存至: {output_file}")


def visualize_all_variables_comparison(features_dir, month, shp_path, output_file):
    """
    可视化所有变量的特征对比（4×3网格）

    Parameters:
    - features_dir: 特征文件目录
    - month: 月份 (1-12)
    - shp_path: 省界文件路径
    - output_file: 输出文件路径
    """
    # 读取数据
    feature_file = f"{features_dir}/features_{month:02d}.nc"
    ds = xr.open_dataset(feature_file)
    variables = ['u10', 'v10', 'fdir', 'ssrd']

    # 读取地理边界
    guizhou = gpd.read_file(shp_path).to_crs(epsg=4326)

    # 创建大型网格布局
    fig = plt.figure(figsize=(18, 16), facecolor='white')
    proj = ccrs.PlateCarree()

    # 计算范围
    min_lon, min_lat, max_lon, max_lat = guizhou.total_bounds
    pad_lon = (max_lon - min_lon) * 0.05
    pad_lat = (max_lat - min_lat) * 0.05
    extent = [min_lon - pad_lon, max_lon + pad_lon, min_lat - pad_lat, max_lat + pad_lat]

    # 省外遮罩
    full_extent = box(extent[0], extent[2], extent[1], extent[3])
    outside_poly = full_extent.difference(guizhou.geometry.union_all())

    lons = ds.longitude.values
    lats = ds.latitude.values
    mask = ds["use_morlet_mask"].values

    for i, var in enumerate(variables):
        # STFT图
        ax1 = fig.add_subplot(4, 3, i * 3 + 1, projection=proj)
        ax1.set_extent(extent, crs=proj)

        stft_data = ds[f"{var}_STFT"].values
        stft_masked = np.where(~mask, stft_data, np.nan)
        valid_stft = stft_masked[~np.isnan(stft_masked)]

        if len(valid_stft) > 0:
            vmin, vmax = np.percentile(valid_stft, [5, 95])
            mesh1 = ax1.contourf(lons, lats, stft_masked, levels=30,
                                 cmap='viridis', vmin=vmin, vmax=vmax,
                                 transform=proj, extend='both')
            plt.colorbar(mesh1, ax=ax1, shrink=0.6)

        ax1.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
        ax1.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=0.8, zorder=4)
        ax1.set_title(f'{var.upper()} - STFT', fontsize=10)
        ax1.spines['geo'].set_visible(False)

        # Morlet图
        ax2 = fig.add_subplot(4, 3, i * 3 + 2, projection=proj)
        ax2.set_extent(extent, crs=proj)

        morlet_data = ds[f"{var}_Morlet"].values
        morlet_masked = np.where(mask, morlet_data, np.nan)
        valid_morlet = morlet_masked[~np.isnan(morlet_masked)]

        if len(valid_morlet) > 0:
            vmin, vmax = np.percentile(valid_morlet, [5, 95])
            mesh2 = ax2.contourf(lons, lats, morlet_masked, levels=30,
                                 cmap='plasma', vmin=vmin, vmax=vmax,
                                 transform=proj, extend='both')
            plt.colorbar(mesh2, ax=ax2, shrink=0.6)

        ax2.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
        ax2.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=0.8, zorder=4)
        ax2.set_title(f'{var.upper()} - Morlet', fontsize=10)
        ax2.spines['geo'].set_visible(False)

        # 掩码图（只在第一行显示）
        if i == 0:
            ax3 = fig.add_subplot(4, 3, 3, projection=proj)
            ax3.set_extent(extent, crs=proj)

            mask_colors = ['lightblue', 'orange']
            mask_cmap = ListedColormap(mask_colors)
            mesh3 = ax3.contourf(lons, lats, mask.astype(int), levels=[0, 0.5, 1],
                                 cmap=mask_cmap, transform=proj)

            ax3.add_geometries([outside_poly], crs=proj, facecolor='white', edgecolor='none', zorder=3)
            ax3.add_geometries(guizhou.geometry, crs=proj, edgecolor='black', facecolor='none', linewidth=0.8, zorder=4)
            ax3.set_title('Method Selection\n(Blue=STFT, Orange=Morlet)', fontsize=10)
            ax3.spines['geo'].set_visible(False)

    plt.suptitle(f'All Variables Feature Comparison - Month {month:02d}', fontsize=16, y=0.95)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    ds.close()
    print(f"✅ 全变量对比图 Month {month:02d} 完成")
    print(f"💾 保存至: {output_file}")


# 使用示例
if __name__ == "__main__":
    features_dir = r"D:\project1\features"
    shp_path = r"D:\project1\贵州省\贵州省.shp"

    # 1. 单月单变量详细对比
    visualize_single_month_features(
        features_dir=features_dir,
        month=7,  # 7月数据
        variable='u10',  # u10风速
        shp_path=shp_path,
        output_file=r"D:\project1\visualization\u10_features_month07.png"
    )

    # 2. 年平均特征分析
    visualize_annual_average_features(
        features_dir=features_dir,
        variable='u10',
        shp_path=shp_path,
        output_file=r"D:\project1\visualization\u10_annual_average.png"
    )

    # 3. 全变量对比（某个月）
    visualize_all_variables_comparison(
        features_dir=features_dir,
        month=7,
        shp_path=shp_path,
        output_file=r"D:\project1\visualization\all_variables_month07.png"
    )