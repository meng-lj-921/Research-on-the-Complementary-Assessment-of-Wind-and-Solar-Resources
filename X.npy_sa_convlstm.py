import os
import numpy as np
import xarray as xr
from sklearn.model_selection import train_test_split

# ----------------- 配置 -----------------
months = [f"{i:02d}" for i in range(1, 13)]
era5_base_path = r"D:\project1\ERA5"
window_size = 6  # 时间窗口长度
output_dir = "./prepared_data_baseline"
os.makedirs(output_dir, exist_ok=True)

# ----------------- 功能函数 -----------------
def compute_instantaneous(accum_data):
    return (accum_data[1:] - accum_data[:-1]) / 3600  # 转化为瞬时值（单位一致）

def load_month_data(month):
    instant_path = os.path.join(era5_base_path, month, "data_stream-oper_stepType-instant.nc")
    accum_path = os.path.join(era5_base_path, month, "data_stream-oper_stepType-accum.nc")

    ds_instant = xr.open_dataset(instant_path)
    ds_accum = xr.open_dataset(accum_path)

    u10 = ds_instant["u10"].values
    v10 = ds_instant["v10"].values
    ssrd = compute_instantaneous(ds_accum["ssrd"].values)
    fdir = compute_instantaneous(ds_accum["fdir"].values)

    # 对齐时间长度
    u10 = u10[1:]
    v10 = v10[1:]

    main_features = np.stack([u10, v10, ssrd, fdir], axis=-1)  # [T, H, W, 4]
    print(f"[DEBUG] main_features shape: {main_features.shape}")
    return main_features

# ----------------- 构建样本 -----------------
X_all = []
Y_all = []

for month in months:
    print(f"[INFO] Processing month {month}...")
    main_feats = load_month_data(month)
    total_frames = main_feats.shape[0]

    for t in range(total_frames - window_size):
        x_main = main_feats[t:t+window_size]  # [T, H, W, 4]
        y = main_feats[t + window_size]       # [H, W, 4]

        X_all.append(x_main)
        Y_all.append(np.expand_dims(y, axis=0))  # [1, H, W, 4]

X_all = np.array(X_all)  # [N, T, H, W, 4]
Y_all = np.array(Y_all)  # [N, 1, H, W, 4]

# ----------------- 划分并保存 -----------------
X_train, X_test, Y_train, Y_test = train_test_split(X_all, Y_all, test_size=0.2, random_state=42)

np.save(os.path.join(output_dir, "X_train_convlstm.npy"), X_train)
np.save(os.path.join(output_dir, "Y_train_convlstm.npy"), Y_train)
np.save(os.path.join(output_dir, "X_test_convlstm.npy"), X_test)
np.save(os.path.join(output_dir, "Y_test_convlstm.npy"), Y_test)

print("[INFO] 基础版本数据处理完毕，训练集与测试集已保存。")
