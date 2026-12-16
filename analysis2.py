#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
viz_save.py  (fixed)
保存两张 PNG:
1) time_series.png       空间平均时间序列
2) frame_<idx>_maps.png  指定帧预测/真实热力图
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# ==== 路径 / 帧号（自己改） ===========================================
PRED_PATH  = Path('./results/preds_v5_sliding_window_with_mae_iterative_compensation.npy')
TRUTH_PATH = Path('./results/targets_v5_sliding_window.npy')
RAW_PATH   = Path('./results/preds_v5_sliding_window_with_mae_iterative_compensation_raw.npy')
FRAME_IDX  = 420
# ----------------------------------------------------------------------

VAR_NAMES = ['u10', 'v10', 'ssrd', 'fdir']
CMAP      = 'viridis'
plt.rcParams['font.size'] = 11


def _load(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path)
    print(f'[INFO] loaded {path}  shape {arr.shape}')
    return arr


def _to_hwc(arr: np.ndarray, name: str) -> np.ndarray:
    """
    把数组转成 [N, 25, 29, 4]，支持以下输入格式:
    - [N, 25, 29, 4]   (已正确)
    - [N, 4, 25, 29]   (C, H, W)
    - [N, 29, 4, 25]   (W, C, H)  ← 你现在的 targets
    其余格式会抛错
    """
    if arr.ndim != 4:
        raise ValueError(f'{name} expected 4-D but got {arr.shape}')

    N, d1, d2, d3 = arr.shape

    if (d1, d2, d3) == (25, 29, 4):          # OK
        return arr
    if (d1, d2, d3) == (4, 25, 29):          # [N,C,H,W]
        return arr.transpose(0, 2, 3, 1)      # -> [N,H,W,C]
    if (d1, d2, d3) == (29, 4, 25):          # [N,W,C,H]
        return arr.transpose(0, 3, 1, 2)      # -> [N,H,W,C]

    raise ValueError(f"Unrecognized shape for {name}: {arr.shape}")


def save_time_series(pred, truth, raw=None, out_path='time_series.png'):
    pred_m  = pred.mean(axis=(1, 2))
    truth_m = truth.mean(axis=(1, 2))
    raw_m   = raw.mean(axis=(1, 2)) if raw is not None else None

    x = np.arange(pred.shape[0])
    fig, axes = plt.subplots(len(VAR_NAMES), 1,
                             figsize=(10, 2.2 * len(VAR_NAMES)),
                             sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(x, truth_m[:, i], label='Truth', color='black', lw=1.3)
        if raw is not None:
            ax.plot(x, raw_m[:, i], label='Pred (raw)', color='grey',
                    lw=1, ls='--')
        ax.plot(x, pred_m[:, i], label='Pred (corrected)', color='tab:blue')
        ax.set_ylabel(VAR_NAMES[i])
        ax.grid(alpha=.3)
        if i == 0:
            ax.legend(ncol=3, fontsize=9)
    axes[-1].set_xlabel('Frame index')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f'[SAVE] {out_path}')


def save_single_frame(pred, truth, idx, out_path):
    if idx < 0 or idx >= pred.shape[0]:
        raise ValueError(f'FRAME_IDX 超出范围 (0–{pred.shape[0]-1})')
    pred_f, truth_f = pred[idx], truth[idx]

    nrow = len(VAR_NAMES)
    fig, axes = plt.subplots(nrow, 2, figsize=(8, 2.2 * nrow),
                             sharex='col', sharey='row')
    vmax = {c: max(pred_f[..., c].max(), truth_f[..., c].max())
            for c in range(len(VAR_NAMES))}
    vmin = {c: min(pred_f[..., c].min(), truth_f[..., c].min())
            for c in range(len(VAR_NAMES))}

    for c, var in enumerate(VAR_NAMES):
        im0 = axes[c, 0].imshow(pred_f[..., c], cmap=CMAP,
                                vmin=vmin[c], vmax=vmax[c], origin='lower')
        axes[c, 0].set_ylabel(var)
        axes[c, 0].set_title('Pred')

        im1 = axes[c, 1].imshow(truth_f[..., c], cmap=CMAP,
                                vmin=vmin[c], vmax=vmax[c], origin='lower')
        axes[c, 1].set_title('Truth')

        plt.colorbar(im1, ax=axes[c, :].ravel().tolist(),
                     orientation='vertical', fraction=.02, pad=0.02,
                     ticks=np.linspace(vmin[c], vmax[c], 5))

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])

    plt.suptitle(f'Frame #{idx}', y=0.92, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f'[SAVE] {out_path}')


def main():
    pred  = _to_hwc(_load(PRED_PATH),  'pred')
    truth = _to_hwc(_load(TRUTH_PATH), 'truth')
    raw   = _to_hwc(_load(RAW_PATH), 'raw') if RAW_PATH.exists() else None

    # 1) 时间序列
    save_time_series(pred, truth, raw,
                     out_path=PRED_PATH.parent / 'time_series.png')

    # 2) 单帧热力图
    save_single_frame(pred, truth, FRAME_IDX,
                      out_path=PRED_PATH.parent / f'frame_{FRAME_IDX}_maps.png')


if __name__ == '__main__':
    main()
