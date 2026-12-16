import os
import numpy as np
import pandas as pd

import geopandas as gpd
from shapely.geometry import Point

# =========================
# CONFIG (EDIT)
# =========================
P_WIND_PERMW = r"E:\project1\era5_for_power_final\P_wind_MW_perMW.npy"  # (T,25,29)
P_PV_PERMW   = r"E:\project1\era5_for_power_final\P_pv_MW_perMW.npy"    # (T,25,29)

LAT_GRID_NPY = r"E:\project1\era5_for_power_final\era5_grid_lat.npy"         # (25,29)
LON_GRID_NPY = r"E:\project1\era5_for_power_final\era5_grid_lon.npy"         # (25,29)

# Prefecture boundary for Guizhou: shp/geojson
PREFECTURE_ADMIN_PATH = r"E:\project1\贵州省\gadm41_CHN_2.shp"
CITY_NAME_FIELD = "NAME_2"   # change to your actual field, e.g. "市", "NAME_2", etc.

# Installed capacity options (choose ONE)
# Option A: Provide a CSV of installed capacities by city (MW)
CITY_CAPACITY_CSV = r""  # e.g. r"E:\project1\installed_capacity_by_city.csv"
CITY_CAPACITY_CITY_COL = "city_name"
CITY_CAPACITY_MW_COL   = "installed_mw"

# Option B: If you don't have installed capacities yet, set a uniform MW per grid cell
UNIFORM_MW_PER_CELL = 1.0

# Time settings
DT_H = 1.0  # hourly
ANNUAL_HOURS = 8760.0

OUT_CSV = r"E:\project1\era5_for_power_final\prefecture_cf_aep.csv"

# =========================
# helpers
# =========================
def make_points_gdf(lat_grid, lon_grid, crs="EPSG:4326"):
    H, W = lat_grid.shape
    rows = []
    for i in range(H):
        for j in range(W):
            rows.append((i, j, Point(float(lon_grid[i, j]), float(lat_grid[i, j]))))
    return gpd.GeoDataFrame(rows, columns=["i", "j", "geometry"], crs=crs)

def safe_read_admin(path):
    admin = gpd.read_file(path)
    if admin.crs is None:
        # Most admin boundary files are EPSG:4326; set properly if yours differs
        admin = admin.set_crs("EPSG:4326")
    return admin

def annualize_factor(T, dt_h):
    # if T is not 8760 hours, scale to annual equivalent
    return ANNUAL_HOURS / (T * dt_h)

# =========================
# main
# =========================
def main():
    P_wind = np.load(P_WIND_PERMW).astype(np.float64)
    P_pv   = np.load(P_PV_PERMW).astype(np.float64)

    if P_wind.shape != P_pv.shape:
        raise ValueError(f"Shape mismatch: wind {P_wind.shape}, pv {P_pv.shape}")

    T, H, W = P_wind.shape

    lat_grid = np.load(LAT_GRID_NPY).astype(np.float64)
    lon_grid = np.load(LON_GRID_NPY).astype(np.float64)
    if lat_grid.shape != (H, W) or lon_grid.shape != (H, W):
        raise ValueError(f"Lat/lon grid shape must be {(H,W)}, got {lat_grid.shape}, {lon_grid.shape}")

    # --- sanity checks for engineering meaning ---
    # per-MW power should be in [0, 1] typically; allow small numerical noise
    for name, arr in [("P_wind", P_wind), ("P_pv", P_pv)]:
        mx = float(np.nanmax(arr))
        if mx > 1.05:
            print(f"WARNING: {name} has max {mx:.3f} > 1.05. "
                  f"If this is per-MW, ensure you applied rated power clipping / inverter limits.")

    # --- grid-cell CF and FLH (MWh/MW) over the available period ---
    P_total = P_wind + P_pv

    # CF = mean power per MW over time (since dt=1h)
    CF_wind  = np.nanmean(P_wind,  axis=0)
    CF_pv    = np.nanmean(P_pv,    axis=0)
    CF_total = np.nanmean(P_total, axis=0)

    # FLH (full-load hours) over period: MWh/MW
    FLH_wind  = np.nansum(P_wind,  axis=0) * DT_H
    FLH_pv    = np.nansum(P_pv,    axis=0) * DT_H
    FLH_total = np.nansum(P_total, axis=0) * DT_H

    ann_fac = annualize_factor(T, DT_H)
    FLH_wind_ann  = FLH_wind  * ann_fac
    FLH_pv_ann    = FLH_pv    * ann_fac
    FLH_total_ann = FLH_total * ann_fac

    # --- spatial join grid cells to prefectures ---
    pts = make_points_gdf(lat_grid, lon_grid, crs="EPSG:4326")
    admin = safe_read_admin(PREFECTURE_ADMIN_PATH)

    if CITY_NAME_FIELD not in admin.columns:
        raise ValueError(f"Field '{CITY_NAME_FIELD}' not found. Available: {list(admin.columns)}")

    if admin.crs != pts.crs:
        admin = admin.to_crs(pts.crs)

    joined = gpd.sjoin(pts, admin[[CITY_NAME_FIELD, "geometry"]], how="left", predicate="within")
    if joined[CITY_NAME_FIELD].isna().all():
        raise RuntimeError("All points failed to join. Check boundary coverage and CRS.")

    # Build (i,j) -> city map
    city_map = joined.set_index(["i", "j"])[CITY_NAME_FIELD].to_dict()

    # Installed capacity per grid cell (MW) derived from either city table or uniform
    cap_cell = np.full((H, W), float(UNIFORM_MW_PER_CELL), dtype=np.float64)

    city_cap = None
    if CITY_CAPACITY_CSV and os.path.exists(CITY_CAPACITY_CSV):
        city_cap = pd.read_csv(CITY_CAPACITY_CSV)
        if CITY_CAPACITY_CITY_COL not in city_cap.columns or CITY_CAPACITY_MW_COL not in city_cap.columns:
            raise ValueError("City capacity CSV must contain columns "
                             f"'{CITY_CAPACITY_CITY_COL}' and '{CITY_CAPACITY_MW_COL}'")
        city_cap = dict(zip(city_cap[CITY_CAPACITY_CITY_COL], city_cap[CITY_CAPACITY_MW_COL]))

        # Allocate each city's installed MW uniformly across its cells (simple, but consistent)
        # If later you have a better spatial allocation, replace this block.
        city_to_cells = {}
        for i in range(H):
            for j in range(W):
                c = city_map.get((i, j), None)
                if c is None or (isinstance(c, float) and np.isnan(c)):
                    continue
                city_to_cells.setdefault(c, []).append((i, j))

        for c, cells in city_to_cells.items():
            if c not in city_cap:
                continue
            mw = float(city_cap[c])
            if mw <= 0:
                continue
            per_cell = mw / len(cells)
            for (i, j) in cells:
                cap_cell[i, j] = per_cell

    # --- aggregate to prefecture level ---
    rows = []
    city_set = sorted({v for v in city_map.values() if not (isinstance(v, float) and np.isnan(v))})

    for city in city_set:
        # indices belonging to city
        ij = [(i, j) for i in range(H) for j in range(W) if city_map.get((i, j), None) == city]
        if not ij:
            continue
        ii = np.array([x[0] for x in ij], dtype=int)
        jj = np.array([x[1] for x in ij], dtype=int)

        cap = cap_cell[ii, jj]
        cap_sum = float(np.nansum(cap))
        n_cells = len(ij)

        # Capacity-weighted CF at city level (engineering-correct when capacities exist)
        # CF_city = (sum over cells of (CF_cell * cap_cell)) / (sum cap_cell)
        def cap_weighted_mean(x):
            if cap_sum <= 0:
                return float(np.nanmean(x))
            return float(np.nansum(x * cap) / cap_sum)

        cf_w = cap_weighted_mean(CF_wind[ii, jj])
        cf_s = cap_weighted_mean(CF_pv[ii, jj])
        cf_t = cap_weighted_mean(CF_total[ii, jj])

        # City AEP:
        # If power is per-MW, energy per cell (MWh) = FLH_cell_ann * cap_cell(MW)
        aep_w_gwh = float(np.nansum(FLH_wind_ann[ii, jj]  * cap) / 1000.0)
        aep_s_gwh = float(np.nansum(FLH_pv_ann[ii, jj]    * cap) / 1000.0)
        aep_t_gwh = float(np.nansum(FLH_total_ann[ii, jj] * cap) / 1000.0)

        # Also provide FLH (MWh/MW) at city level (capacity-weighted)
        flh_w = cap_weighted_mean(FLH_wind_ann[ii, jj])
        flh_s = cap_weighted_mean(FLH_pv_ann[ii, jj])
        flh_t = cap_weighted_mean(FLH_total_ann[ii, jj])

        rows.append({
            "city_name": city,
            "n_cells": n_cells,
            "installed_mw_city": cap_sum,  # meaningful if you provided CITY_CAPACITY_CSV; otherwise = n_cells * uniform

            "cf_wind": cf_w,
            "cf_pv": cf_s,
            "cf_total": cf_t,

            "flh_wind_mwh_per_mw": flh_w,
            "flh_pv_mwh_per_mw": flh_s,
            "flh_total_mwh_per_mw": flh_t,

            "aep_wind_gwh": aep_w_gwh,
            "aep_pv_gwh": aep_s_gwh,
            "aep_total_gwh": aep_t_gwh,
        })

    df = pd.DataFrame(rows).sort_values("city_name").reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("Saved:", OUT_CSV)
    print(df.head(20))
    print("\nNotes:")
    print(f"- Input T={T} hours; annualization factor = {ann_fac:.4f}. "
          f"If T=8760, annualization factor=1.")
    if city_cap is None:
        print("- You did NOT provide city installed capacities. AEP is computed using UNIFORM_MW_PER_CELL, "
              "so AEP is NOT an engineering total. Use FLH and CF for engineering-meaningful efficiency, "
              "or provide CITY_CAPACITY_CSV to get real AEP (GWh).")
    else:
        print("- City installed capacities were provided; AEP (GWh) is engineering-meaningful.")

if __name__ == "__main__":
    main()
