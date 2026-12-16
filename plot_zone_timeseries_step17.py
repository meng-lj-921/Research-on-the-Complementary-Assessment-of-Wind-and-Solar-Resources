import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data_dir = r"E:\project1\era5_for_power_final"
zone_dir = os.path.join(data_dir, "zone_aggregation")
out_dir = os.path.join(zone_dir, "figures")
os.makedirs(out_dir, exist_ok=True)

# 时间轴（与你预测一致）
t_start_utc = "2024-10-19 10:00:00"
T = 1754
time_index = pd.date_range(start=pd.Timestamp(t_start_utc, tz="UTC"), periods=T, freq="H")

# 选择要画的zone
zones = ["wscc", "best_zone_mask"]

def load_series(zone):
    Pw = np.load(os.path.join(zone_dir, f"{zone}_Pw_MW.npy")).astype(np.float32)  # (T,)
    Pp = np.load(os.path.join(zone_dir, f"{zone}_Pp_MW.npy")).astype(np.float32)
    Pt = np.load(os.path.join(zone_dir, f"{zone}_Pt_MW.npy")).astype(np.float32)
    return Pw, Pp, Pt

series = {z: load_series(z) for z in zones}

# ===== 自动选一个14天窗口（336小时）=====
win_hours = 14 * 24
Pt_ref = series["wscc"][2]  # 用wscc的Total作为参考挑窗口
if T <= win_hours:
    start_idx = 0
else:
    # 滑动窗口均值最大
    cumsum = np.cumsum(np.insert(Pt_ref, 0, 0.0))
    means = (cumsum[win_hours:] - cumsum[:-win_hours]) / win_hours
    start_idx = int(np.argmax(means))
end_idx = start_idx + win_hours
print("Selected window:", time_index[start_idx], "to", time_index[end_idx-1], "hours:", win_hours)

def plot_zone(zone, Pw, Pp, Pt):
    t = time_index[start_idx:end_idx]
    pw = Pw[start_idx:end_idx]
    pp = Pp[start_idx:end_idx]
    pt = Pt[start_idx:end_idx]

    plt.figure(figsize=(10.5, 4.8))
    ax = plt.gca()
    ax.plot(t, pw, label="Wind (MW)")
    ax.plot(t, pp, label="PV (MW)")
    ax.plot(t, pt, label="Total (MW)")
    ax.set_title(f"Hourly Power Time Series - {zone} (14 days)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Power (MW)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"ts_{zone}_wind_pv_total_14d.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)

# 画各自的三条曲线
for z in zones:
    Pw, Pp, Pt = series[z]
    plot_zone(z, Pw, Pp, Pt)

# ===== 对比：wscc vs best_zone Total =====
t = time_index[start_idx:end_idx]
Pt_wscc = series["wscc"][2][start_idx:end_idx]
Pt_best = series["best_zone_mask"][2][start_idx:end_idx]

plt.figure(figsize=(10.5, 4.8))
ax = plt.gca()
ax.plot(t, Pt_wscc, label="WSCC Total (MW)")
ax.plot(t, Pt_best, label="Best Zone Total (MW)")
ax.set_title("Total Power Comparison (14 days)")
ax.set_xlabel("Time (UTC)")
ax.set_ylabel("Power (MW)")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend()
plt.tight_layout()
out_path = os.path.join(out_dir, "ts_total_wscc_vs_best_14d.png")
plt.savefig(out_path, dpi=300)
plt.close()
print("Saved:", out_path)

print("All time series figures saved to:", out_dir)
