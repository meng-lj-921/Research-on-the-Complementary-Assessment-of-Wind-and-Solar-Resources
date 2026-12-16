import pandas as pd
import numpy as np

# 你的文件路径
csv_path = r"E:\project1\30-years-mean-wpd.csv"

# 自动识别分隔符（逗号/制表符/分号）
df = pd.read_csv(csv_path, sep=None, engine="python")

print("=== 文件基本信息 ===")
print("行数 × 列数：", df.shape)
print("列名：", list(df.columns))
print()

print("=== 前5行内容 ===")
print(df.head())
print()

print("=== 每列缺失值比例 ===")
print(df.isna().mean())
print()

# 检查可能的经纬度和值列
lower_cols = [c.lower() for c in df.columns]
lat_candidates = [c for c in df.columns if 'lat' in c.lower() or '纬' in c]
lon_candidates = [c for c in df.columns if 'lon' in c.lower() or '经' in c]
val_candidates = [c for c in df.columns if any(k in c.lower() for k in ['value', 'wpd', 'wind', 'speed', 'val', '功率'])]

print("可能的纬度列：", lat_candidates)
print("可能的经度列：", lon_candidates)
print("可能的值列：", val_candidates)
print()

# 打印统计概览（只针对数值列）
print("=== 数值列统计描述 ===")
print(df.describe())
