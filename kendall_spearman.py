import numpy as np
from scipy.stats import spearmanr, kendalltau
from pathlib import Path
import pandas as pd, datetime as dt

# ----------------------------------------------------
# ①  路径设置（只改这一处）
root = Path(r'D:\wdq\project1\NODE-SA-ConvLSTM_prediction_result')

pred_f = root / 'node_sa_convlstm_predictions_denorm_20250704_202438.npy'
mask_f = root / 'node_sa_convlstm_masks_20250704_202438.npy'
# ----------------------------------------------------

print('⏳ loading arrays …')
pred = np.load(pred_f, mmap_mode='r')   # (T, 4, H, W)
mask = np.load(mask_f, mmap_mode='r')   # (T, H, W)

T = min(pred.shape[0], mask.shape[0])   # 保底同步
pred = pred[:T]
mask = mask[:T]

# --------- 通道索引 ----------
# 0: u10 , 1: v10 , 2: ssrd , 3: fdir
pairs = [
    ('u10',  0, 'ssrd', 2),
    ('v10',  1, 'ssrd', 2),
    ('u10',  0, 'fdir', 3),
    ('v10',  1, 'fdir', 3)
]

# --------- 展平 & 白天掩码 ----------
pred_f = pred.reshape(T, 4, -1)         # (T, C, Npix)
day    = (mask.reshape(T, -1) > 0)      # (T, Npix)

results = []

print('\n📊  Cross-Variable Rank Correlation (Daytime)')
for x_name, x_idx, y_name, y_idx in pairs:
    x_vals = pred_f[:, x_idx][day]
    y_vals = pred_f[:, y_idx][day]

    rho, _ = spearmanr(x_vals, y_vals)
    tau, _ = kendalltau(x_vals, y_vals)

    results.append((f'{x_name}-{y_name}', rho, tau))
    print(f'{x_name:4s} ↔ {y_name:4s}   Spearman ρ = {rho: .4f}   |   Kendall τ = {tau: .4f}')

# --------- 可选：保存为 CSV ----------
df = pd.DataFrame(results, columns=['Pair', 'Spearman_rho', 'Kendall_tau'])
csv_name = f'cross_corr_day_{dt.datetime.now():%Y%m%d_%H%M%S}.csv'
df.to_csv(csv_name, index=False)
print(f'\n✅  CSV saved → {csv_name}')
