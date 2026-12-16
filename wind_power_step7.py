import numpy as np
import pandas as pd

# ====== 文件路径（按你的实际路径）======
u100_path = r"E:\project1\era5_for_power_final\u100.npy"
v100_path = r"E:\project1\era5_for_power_final\v100.npy"
mask_path = r"E:\project1\NODE-SA-ConvLSTM_prediction_result\node_sa_convlstm_masks_20250704_202438.npy"  # 你原来的mask（可选）

# ====== 时间轴（与你预测一致）======
t_start_utc = "2024-10-19 10:00:00"
T = 1754
time_index = pd.date_range(
    start=pd.Timestamp(t_start_utc, tz="UTC"),
    periods=T, freq="H"
)

# ====== 风机/场站参数：先用简化功率曲线（单位装机1MW）======
P_rated_MW = 1.0
U_ci = 3.0
U_r  = 12.0
U_co = 25.0

def power_curve_cubic(U, P_rated=1.0, U_ci=3.0, U_r=12.0, U_co=25.0):
    """
    U: numpy array (T,H,W)
    return: P (T,H,W) in MW for a turbine/farm rated at P_rated
    """
    P = np.zeros_like(U, dtype=np.float32)

    # 区间1：切入前
    # P already 0

    # 区间2：切入到额定（立方爬升）
    m2 = (U >= U_ci) & (U < U_r)
    P[m2] = P_rated * ((U[m2]**3 - U_ci**3) / (U_r**3 - U_ci**3))

    # 区间3：额定到切出
    m3 = (U >= U_r) & (U < U_co)
    P[m3] = P_rated

    # 区间4：切出后仍为0
    return P

# ====== 读取数据 ======
u100 = np.load(u100_path).astype(np.float32)  # (T,25,29)
v100 = np.load(v100_path).astype(np.float32)

# 风速（100m）
U100 = np.sqrt(u100**2 + v100**2)

# 功率（单位装机1MW）
P_wind = power_curve_cubic(U100, P_rated=P_rated_MW, U_ci=U_ci, U_r=U_r, U_co=U_co)

# 可选：如果你想只在有效区域统计（mask=1）
# 注意：你的mask是来自辐射日照掩膜，主要用于PV；风电一般不需要。
# 这里默认不使用mask做风电过滤。
# 如果你有“风电可开发区域mask”，才建议乘上。
# mask = np.load(mask_path).astype(np.float32)  # (1754,25,29)
# P_wind = P_wind * mask

# ====== 计算指标：格点层面年化/期间电量与容量因子 ======
# 本时段总电量（MWh/每MW装机），因为每步1小时：sum(MW)*1h = MWh
E_wind_MWh_perMW = P_wind.sum(axis=0)  # (25,29)

# 期间容量因子（本段时间长度，不是全年）
CF_period = E_wind_MWh_perMW / (P_rated_MW * T)

print("Wind power computed.")
print("P_wind shape:", P_wind.shape)
print("U100 min/max:", float(U100.min()), float(U100.max()))
print("P_wind min/max:", float(P_wind.min()), float(P_wind.max()))
print("CF_period min/max:", float(CF_period.min()), float(CF_period.max()))
print("Domain-mean CF_period:", float(CF_period.mean()))

# 保存结果（可选）
np.save(r"E:\project1\era5_for_power_final\P_wind_MW_perMW.npy", P_wind)  # (T,25,29)
np.save(r"E:\project1\era5_for_power_final\CF_wind_period.npy", CF_period)  # (25,29)
