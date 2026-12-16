import xarray as xr
import numpy as np

# 加载数据
file_path = 'D:\\2001_01_01\\wrfout_1km_2001_01_01_00.nc'
ds = xr.open_dataset(file_path)

# 打印数据集的基本信息
print("数据集基本信息:")
print(ds)

# 检查关键变量
variables_to_check = [
    'T',       # 温度
    'XLAT',    # 纬度
    'XLONG',   # 经度
    'HGT',     # 地形高度
    'U',       # U 风分量
    'V',       # V 风分量
    'PH',      # 位势高度
    'PHB',     # 基础位势高度
    'P',       # 气压
    'PB',      # 基础气压
    'QVAPOR',  # 水汽混合比
]

# 检查每个变量的信息
print("\n检查关键变量:")
for var in variables_to_check:
    if var in ds:
        print(f"\n变量: {var}")
        print(f"维度: {ds[var].dims}")
        print(f"形状: {ds[var].shape}")
        print(f"数据类型: {ds[var].dtype}")
        print(f"最小值: {np.nanmin(ds[var].values)}")
        print(f"最大值: {np.nanmax(ds[var].values)}")
        print(f"单位: {ds[var].attrs.get('units', '无单位信息')}")
        print(f"描述: {ds[var].attrs.get('description', '无描述信息')}")
    else:
        print(f"\n变量 {var} 不存在于数据集中！")