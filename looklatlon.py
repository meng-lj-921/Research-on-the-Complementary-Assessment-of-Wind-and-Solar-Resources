import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pyproj

# 加载数据
file_path = 'D:\\2001_01_01\\wrfout_1km_2001_01_01_00.nc'
ds = xr.open_dataset(file_path)

# 提取兰伯特投影参数
map_proj = ds.attrs.get('MAP_PROJ', 1)              # 1=兰伯特投影
truelat1 = ds.attrs.get('TRUELAT1', 30.0)          # 标准纬度1
truelat2 = ds.attrs.get('TRUELAT2', 60.0)          # 标准纬度2
stand_lon = ds.attrs.get('STAND_LON', 107.0)       # 标准经线
cen_lat = ds.attrs.get('MOAD_CEN_LAT', 27.0)       # 中心纬度
cen_lon = ds.attrs.get('CEN_LON', 110.0)           # 中心经度

# 定义兰伯特投影坐标系
lambert_proj = pyproj.Proj(
    proj='lcc',
    lat_1=truelat1,
    lat_2=truelat2,
    lat_0=cen_lat,
    lon_0=stand_lon,
    a=6370000,  # 地球半径（单位：米）
    b=6370000,
)

# 定义目标坐标系（WGS84，自然经纬度）
wgs84_proj = pyproj.Proj(proj='latlong', datum='WGS84')

# 获取原始网格的经纬度（XLONG和XLAT）
lon = ds['XLONG'].data
lat = ds['XLAT'].data

# 检查并处理lon和lat中的NaN或Inf值
lon = np.nan_to_num(lon, nan=0.0)
lat = np.nan_to_num(lat, nan=0.0)

# 将兰伯特投影坐标转换为自然经纬度坐标
lon_nat, lat_nat = pyproj.transform(lambert_proj, wgs84_proj, lon, lat)

# 提取U10数据
u10 = ds['U10'].data

# 检查并处理U10数据中的非有限值
u10 = np.nan_to_num(u10, nan=0.0)

# 创建绘图
plt.figure(figsize=(12, 8))

# 使用pcolormesh绘制数据，传入自然经纬度网格
plot = plt.pcolormesh(
    lon_nat,           # 自然经度网格
    lat_nat,           # 自然纬度网格
    u10,               # U10数据
    shading='auto',    # 自动处理网格
    cmap='viridis'     # 颜色映射
)

# 设置坐标轴范围和标签
print(f"Lon自然范围: {lon_nat.min():.2f} ~ {lon_nat.max():.2f} °E")
print(f"Lat自然范围: {lat_nat.min():.2f} ~ {lat_nat.max():.2f} °N")
plt.xlabel('Longitude (°E)')
plt.ylabel('Latitude (°N)')

# 添加颜色条
cbar = plt.colorbar(plot)
cbar.set_label('U10 Wind Speed (m/s)')

# 添加标题
plt.title('U10 Wind Speed in Natural Lat-Lon Coordinates')

# 显示图形
plt.show()