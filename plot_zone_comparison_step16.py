import os
import csv
import numpy as np
import matplotlib.pyplot as plt

data_dir = r"E:\project1\era5_for_power_final"
zone_dir = os.path.join(data_dir, "zone_aggregation")
csv_path = os.path.join(zone_dir, "zone_summary.csv")

out_dir = os.path.join(zone_dir, "figures")
os.makedirs(out_dir, exist_ok=True)

# 你关心的三个zone（和你zone keys一致）
ZONE_ORDER = ["wind_mean", "wscc", "best_zone_mask"]
ZONE_LABEL = {
    "wind_mean": "Domain Mean",
    "wscc": "WSCC Optimal",
    "best_zone_mask": "Best Zone",
}

# ===== 读CSV到dict =====
rows = {}
with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows[r["zone"]] = r

missing = [z for z in ZONE_ORDER if z not in rows]
if missing:
    raise ValueError(f"Missing zones in CSV: {missing}. Available: {list(rows.keys())}")

def get_float(zone, key):
    return float(rows[zone][key])

# ===== 组装指标 =====
cf_w = [get_float(z, "CF_wind_mean") for z in ZONE_ORDER]
cf_p = [get_float(z, "CF_pv_mean") for z in ZONE_ORDER]
cf_t = [get_float(z, "CF_total_mean") for z in ZONE_ORDER]
corr = [get_float(z, "corr_mean") for z in ZONE_ORDER]
compl = [get_float(z, "compl_mean") for z in ZONE_ORDER]
npts = [int(float(rows[z]["n_points"])) for z in ZONE_ORDER]

xlabels = [ZONE_LABEL[z] for z in ZONE_ORDER]
x = np.arange(len(ZONE_ORDER))

def barplot(values, title, ylabel, fname):
    plt.figure(figsize=(7.2, 4.8))
    ax = plt.gca()
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{xlabels[i]}\n(n={npts[i]})" for i in range(len(xlabels))])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 标注数值
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)

barplot(cf_w, "Wind Capacity Factor (Period)", "Capacity Factor", "bar_CF_wind.png")
barplot(cf_p, "PV Capacity Factor (Period)", "Capacity Factor", "bar_CF_pv.png")
barplot(cf_t, "Total Capacity Factor (Wind+PV, Period)", "Capacity Factor", "bar_CF_total.png")
barplot(corr, "Correlation (Wind vs PV, Hourly)", "Correlation", "bar_corr_wind_pv.png")
barplot(compl, "Complementarity Index (0-1)", "Index", "bar_complementarity.png")

# ===== 可选：箱线图（展示格点分布）=====
# 如果你希望看“最优区内部的空间分布差异”，这张图很有用
# 这里用 zone mask + CF arrays 做箱线图
CF_wind_grid = np.load(os.path.join(data_dir, "CF_wind_period.npy")).astype(np.float32)
CF_pv_grid   = np.load(os.path.join(data_dir, "CF_pv_period.npy")).astype(np.float32)
corr_grid    = np.load(os.path.join(data_dir, "corr_wind_pv.npy")).astype(np.float32)

def load_mask(z):
    return np.load(os.path.join(zone_dir, f"{z}_mask.npy")).astype(bool)

masks = [load_mask(z) for z in ZONE_ORDER]

def boxplot_grid(grid, title, ylabel, fname):
    data = [grid[m].ravel() for m in masks]
    plt.figure(figsize=(7.2, 4.8))
    ax = plt.gca()
    ax.boxplot(data, labels=xlabels, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)

boxplot_grid(CF_wind_grid, "Distribution of Wind CF (Grid Cells)", "Capacity Factor", "box_CF_wind.png")
boxplot_grid(CF_pv_grid, "Distribution of PV CF (Grid Cells)", "Capacity Factor", "box_CF_pv.png")
boxplot_grid(corr_grid, "Distribution of Corr(Wind, PV) (Grid Cells)", "Correlation", "box_corr_wind_pv.png")

print("All comparison figures saved to:", out_dir)
