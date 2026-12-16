import os
import numpy as np

# ===== 路径 =====
zone_path = r"E:\project1\NODE-SA-ConvLSTM_prediction_result\wind_solar_optimal_zones_dict.npy"

data_dir = r"E:\project1\era5_for_power_final"
P_wind_path = os.path.join(data_dir, "P_wind_MW_perMW.npy")
P_pv_path   = os.path.join(data_dir, "P_pv_MW_perMW.npy")

CF_wind_path = os.path.join(data_dir, "CF_wind_period.npy")
CF_pv_path   = os.path.join(data_dir, "CF_pv_period.npy")
corr_path    = os.path.join(data_dir, "corr_wind_pv.npy")
compl_path   = os.path.join(data_dir, "compl_index.npy")

lat_path = r"E:\project1\lat_grid.npy"
lon_path = r"E:\project1\lon_grid.npy"

out_dir = os.path.join(data_dir, "zone_aggregation")
os.makedirs(out_dir, exist_ok=True)

# ===== 读数据 =====
zones_obj = np.load(zone_path, allow_pickle=True).item()  # dict
P_wind = np.load(P_wind_path).astype(np.float32)  # (T,25,29)
P_pv   = np.load(P_pv_path).astype(np.float32)    # (T,25,29)

CF_wind = np.load(CF_wind_path).astype(np.float32)  # (25,29)
CF_pv   = np.load(CF_pv_path).astype(np.float32)    # (25,29)
corr_wp = np.load(corr_path).astype(np.float32)     # (25,29)
compl   = np.load(compl_path).astype(np.float32)    # (25,29)

lat = np.load(lat_path).astype(np.float32)  # (25,29)
lon = np.load(lon_path).astype(np.float32)  # (25,29)

T, H, W = P_wind.shape
assert (H, W) == (25, 29)

# ===== 工具：把 zone 的各种可能格式转成 (25,29) bool mask =====
def to_mask(zone_val, H=25, W=29):
    """
    支持的常见格式：
    1) (H,W) 的0/1 mask 或 bool mask
    2) flatten 的长度 H*W 的mask
    3) 索引列表：[(i,j), ...] 或 [[i,j], ...]
    4) 一维索引列表：[k, ...] 其中 k = i*W + j
    5) 经纬度点列表：[(lat,lon), ...] 近邻匹配到网格
    """
    z = zone_val

    # numpy array
    if isinstance(z, np.ndarray):
        if z.shape == (H, W):
            return (z > 0)
        if z.size == H * W:
            return (z.reshape(H, W) > 0)

    # list / tuple
    if isinstance(z, (list, tuple)):
        if len(z) == 0:
            return np.zeros((H, W), dtype=bool)

        # case: list of (i,j)
        first = z[0]
        if isinstance(first, (list, tuple, np.ndarray)) and len(first) == 2:
            a0, b0 = first[0], first[1]
            # 判断是 (i,j) 还是 (lat,lon)
            if (isinstance(a0, (int, np.integer)) and isinstance(b0, (int, np.integer))):
                m = np.zeros((H, W), dtype=bool)
                for (i, j) in z:
                    if 0 <= int(i) < H and 0 <= int(j) < W:
                        m[int(i), int(j)] = True
                return m
            else:
                # 当作 (lat,lon) 列表：就近映射
                m = np.zeros((H, W), dtype=bool)
                for (la, lo) in z:
                    la = float(la); lo = float(lo)
                    # 找最近格点
                    di = np.abs(lat[:,0] - la).argmin()
                    dj = np.abs(lon[0,:] - lo).argmin()
                    m[di, dj] = True
                return m

        # case: list of flatten indices
        if isinstance(first, (int, np.integer)):
            m = np.zeros((H, W), dtype=bool)
            for k in z:
                k = int(k)
                if 0 <= k < H * W:
                    i = k // W
                    j = k % W
                    m[i, j] = True
            return m

    # fallback: try scalar (single index)
    if isinstance(z, (int, np.integer)):
        m = np.zeros((H, W), dtype=bool)
        k = int(z)
        if 0 <= k < H * W:
            m[k // W, k % W] = True
        return m

    raise ValueError(f"Unsupported zone format: type={type(zone_val)}")

# ===== 汇总函数 =====
def summarize_zone(zone_name, mask):
    npts = int(mask.sum())
    if npts == 0:
        return None

    # 区域平均CF（格点平均）
    cf_w = float(CF_wind[mask].mean())
    cf_p = float(CF_pv[mask].mean())
    cf_t = float((CF_wind[mask] + CF_pv[mask]).mean())

    # 区域互补性（格点平均）
    corr_m = float(corr_wp[mask].mean())
    compl_m = float(compl[mask].mean())

    # 区域逐小时总功率：把格点叠加（每格点1MW装机的口径）
    Pw = P_wind[:, mask].sum(axis=1)  # (T,)
    Pp = P_pv[:, mask].sum(axis=1)
    Pt = Pw + Pp

    # 期间总电量（MWh）：sum(MW)*1h
    Ew = float(Pw.sum())
    Ep = float(Pp.sum())
    Et = float(Pt.sum())

    # 保存逐小时曲线
    np.save(os.path.join(out_dir, f"{zone_name}_Pw_MW.npy"), Pw.astype(np.float32))
    np.save(os.path.join(out_dir, f"{zone_name}_Pp_MW.npy"), Pp.astype(np.float32))
    np.save(os.path.join(out_dir, f"{zone_name}_Pt_MW.npy"), Pt.astype(np.float32))
    np.save(os.path.join(out_dir, f"{zone_name}_mask.npy"), mask.astype(np.uint8))

    return {
        "zone": zone_name,
        "n_points": npts,
        "CF_wind_mean": cf_w,
        "CF_pv_mean": cf_p,
        "CF_total_mean": cf_t,
        "E_wind_MWh": Ew,
        "E_pv_MWh": Ep,
        "E_total_MWh": Et,
        "corr_mean": corr_m,
        "compl_mean": compl_m,
    }

# ===== 主流程：遍历zones =====
print("Zone keys:", list(zones_obj.keys())[:20], "...")
results = []
for k, v in zones_obj.items():
    # 文件名安全处理
    zone_name = str(k).replace(" ", "_").replace("/", "_")
    try:
        mask = to_mask(v, H=H, W=W)
    except Exception as e:
        print(f"[Skip] zone={k} parse failed:", e)
        continue

    r = summarize_zone(zone_name, mask)
    if r is not None:
        results.append(r)
        print(f"[OK] {zone_name}: n={r['n_points']} CF_w={r['CF_wind_mean']:.4f} CF_p={r['CF_pv_mean']:.6f} corr={r['corr_mean']:.3f}")

# 排序并保存结果表
results = sorted(results, key=lambda x: x["E_total_MWh"], reverse=True)

# 保存为csv（不用pandas也行）
csv_path = os.path.join(out_dir, "zone_summary.csv")
with open(csv_path, "w", encoding="utf-8") as f:
    cols = list(results[0].keys()) if results else []
    f.write(",".join(cols) + "\n")
    for r in results:
        f.write(",".join(str(r[c]) for c in cols) + "\n")

print("Saved summary CSV:", csv_path)
print("Saved per-zone hourly curves and masks to:", out_dir)
print("Total zones summarized:", len(results))
