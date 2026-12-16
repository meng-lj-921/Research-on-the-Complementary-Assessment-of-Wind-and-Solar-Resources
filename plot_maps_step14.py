import os
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

# ====== 路径 ======
data_dir = r"E:\project1\era5_for_power_final"
lat_path = r"E:\project1\lat_grid.npy"
lon_path = r"E:\project1\lon_grid.npy"

shp_dir = r"E:\project1\贵州省"
shp_prov = os.path.join(shp_dir, "gadm41_CHN_1.shp")
shp_city = os.path.join(shp_dir, "gadm41_CHN_2.shp")  # 地级
shp_cnty = os.path.join(shp_dir, "gadm41_CHN_3.shp")  # 县级

out_dir = os.path.join(data_dir, "maps_upgrade")
os.makedirs(out_dir, exist_ok=True)

# ====== 读网格 ======
lat_grid = np.load(lat_path).astype(np.float32)  # (25,29)
lon_grid = np.load(lon_path).astype(np.float32)

# ERA5是规则网格：lat一维、lon一维
lats = np.unique(lat_grid[:, 0])
lons = np.unique(lon_grid[0, :])

# 确保升序（插值器要求轴单调）
if lats[0] > lats[-1]:
    lats = lats[::-1]
    lat_grid = lat_grid[::-1, :]
    # 同时数据也需要按纬度翻转，这里在插值前处理

if lons[0] > lons[-1]:
    lons = lons[::-1]
    lon_grid = lon_grid[:, ::-1]

# ====== 读数据 ======
CF_wind = np.load(os.path.join(data_dir, "CF_wind_period.npy")).astype(np.float32)
CF_pv   = np.load(os.path.join(data_dir, "CF_pv_period.npy")).astype(np.float32)
corr_wp = np.load(os.path.join(data_dir, "corr_wind_pv.npy")).astype(np.float32)
compl   = np.load(os.path.join(data_dir, "compl_index.npy")).astype(np.float32)

# 如果纬度翻转了，数据也要翻转
if np.unique(lat_grid[:,0])[0] > np.unique(lat_grid[:,0])[-1]:
    # 上面已经翻转lat_grid，这里也翻转数据
    CF_wind = CF_wind[::-1, :]
    CF_pv   = CF_pv[::-1, :]
    corr_wp = corr_wp[::-1, :]
    compl   = compl[::-1, :]

# ====== 读shp并过滤贵州（省、地市、县）=====
def load_gz(path):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)
    # GADM里省名字段通常是NAME_1
    if "NAME_1" not in gdf.columns:
        raise ValueError(f"NAME_1 not found in {path}")
    return gdf[gdf["NAME_1"] == "Guizhou"]

gdf_prov = load_gz(shp_prov)
gdf_city = load_gz(shp_city)
gdf_cnty = load_gz(shp_cnty)

print("Loaded boundaries:", len(gdf_prov), "province,", len(gdf_city), "cities,", len(gdf_cnty), "counties")

# ====== 平滑显示：插值到更细网格（可视化用）=====
def upscale_for_plot(data2d, dlat=0.05, dlon=0.05, method="linear"):
    """
    data2d: (nlat, nlon) on regular grid defined by lats, lons (ascending)
    returns: lon_fine, lat_fine mesh + data_fine
    """
    # 生成细网格
    lat_fine = np.arange(lats.min(), lats.max() + 1e-9, dlat)
    lon_fine = np.arange(lons.min(), lons.max() + 1e-9, dlon)
    LonF, LatF = np.meshgrid(lon_fine, lat_fine)

    # 插值器
    interp = RegularGridInterpolator((lats, lons), data2d, method=method, bounds_error=False, fill_value=np.nan)
    pts = np.stack([LatF.ravel(), LonF.ravel()], axis=-1)
    Z = interp(pts).reshape(LatF.shape).astype(np.float32)

    return LonF, LatF, Z

def plot_one(data2d, title, fname, vmin=None, vmax=None,
             add_city=True, add_county=False, smooth="interp"):
    """
    smooth:
      - "interp": 插值到细网格再imshow（推荐）
      - "gauss": 对原格点高斯平滑后pcolormesh
      - "none": 原始pcolormesh
    """
    plt.figure(figsize=(7, 6))
    ax = plt.gca()

    if smooth == "interp":
        LonF, LatF, Z = upscale_for_plot(data2d, dlat=0.05, dlon=0.05, method="linear")
        im = ax.imshow(
            Z,
            extent=[LonF.min(), LonF.max(), LatF.min(), LatF.max()],
            origin="lower",
            vmin=vmin, vmax=vmax,
            aspect="auto"
        )
    elif smooth == "gauss":
        Z = gaussian_filter(data2d, sigma=0.8)
        im = ax.pcolormesh(lon_grid, lat_grid, Z, shading="auto", vmin=vmin, vmax=vmax)
    else:
        im = ax.pcolormesh(lon_grid, lat_grid, data2d, shading="auto", vmin=vmin, vmax=vmax)

    plt.colorbar(im, ax=ax, shrink=0.85)

    # 边界叠加：省界（粗），地级（中），县界（细）
    gdf_prov.boundary.plot(ax=ax, linewidth=1.4)
    if add_city:
        gdf_city.boundary.plot(ax=ax, linewidth=0.8)
    if add_county:
        gdf_cnty.boundary.plot(ax=ax, linewidth=0.3)

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(lons.min() - 0.2, lons.max() + 0.2)
    ax.set_ylim(lats.min() - 0.2, lats.max() + 0.2)

    plt.tight_layout()
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)

# ====== 出图参数 ======
plot_one(CF_wind, "Wind Capacity Factor (Period)", "map_CF_wind_admin_interp.png",
         vmin=0.0, vmax=float(np.quantile(CF_wind, 0.98)),
         add_city=True, add_county=False, smooth="interp")

plot_one(CF_pv, "PV Capacity Factor (Period)", "map_CF_pv_admin_interp.png",
         vmin=0.0, vmax=float(np.quantile(CF_pv, 0.98)),
         add_city=True, add_county=False, smooth="interp")

plot_one(corr_wp, "Correlation: Wind vs PV (Hourly)", "map_corr_admin_interp.png",
         vmin=-0.3, vmax=0.3,
         add_city=True, add_county=False, smooth="interp")

# 互补性指数可以考虑加县界（更细），但容易太密；你可切换 add_county=True 看效果
plot_one(compl, "Complementarity Index (0-1)", "map_complementarity_admin_interp.png",
         vmin=0.0, vmax=1.0,
         add_city=True, add_county=False, smooth="interp")

print("All upgraded maps done. Output directory:", out_dir)
