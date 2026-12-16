import pandas as pd

# =========================
# INPUT / OUTPUT
# =========================
IN_CSV  = r"E:\project1\era5_for_power_final\prefecture_cf_aep.csv"
OUT_CSV = r"E:\project1\era5_for_power_final\prefecture_cf_aep_Guizhou_only.csv"

# =========================
# Guizhou prefecture list (GADM NAME_2)
# =========================
GUIZHOU_PREFECTURES = {
    "Guiyang",
    "Zunyi",
    "Liupanshui",
    "Anshun",
    "Bijie",
    "Tongren",
    "Qiandongnan Miao and Dong",
    "Qiannan Buyei and Miao",
    "Qianxinan Buyei and Miao",
}

# =========================
# Columns to DROP
# =========================
DROP_COLUMNS = [
    "n_cells",
    "installed_mw_city",
    "flh_wind_mwh_per_mw",
    "flh_pv_mwh_per_mw",
    "flh_total_mwh_per_mw",
]

# =========================
# main
# =========================
def main():
    df = pd.read_csv(IN_CSV)

    # --- filter Guizhou only ---
    df_gz = df[df["city_name"].isin(GUIZHOU_PREFECTURES)].copy()

    # --- drop unwanted columns (ignore if missing, for robustness) ---
    df_gz = df_gz.drop(columns=[c for c in DROP_COLUMNS if c in df_gz.columns])

    # --- sort for nice presentation ---
    df_gz = df_gz.sort_values("city_name").reset_index(drop=True)

    # --- save ---
    df_gz.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("Filtered Guizhou-only CSV saved to:")
    print(OUT_CSV)
    print("\nPreview:")
    print(df_gz)

    print("\nNotes:")
    print("- Only Guizhou prefecture-level cities are retained.")
    print("- Columns removed:", DROP_COLUMNS)

if __name__ == "__main__":
    main()
