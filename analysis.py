#!/usr/bin/env python3
"""
Improved Visualization Script
- Automatically corrects dimensions (N,29,4,25)⇆(N,25,29,4) as needed
- Generates separate scatter plots for wind speed/radiation (raw prediction vs corrected prediction vs true values)
- Fixed boolean mask indexing bug in accuracy calculations
- Outputs: accuracy_comparison.png, timeseries_comparison.png, wind_radiation_scatter_comparison.png, accuracy_report.txt
"""
import os
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

# -----------------------------------------------------------------------------
# ★ Path Configuration — Modify as needed -------------------------------------
BASE_DIR = Path('.')  # Project root directory
RES_DIR = BASE_DIR / 'results'  # Prediction results directory
PRE_DIR = BASE_DIR / 'preprocessed_v5_sliding'
OUTPUT_DIR = BASE_DIR / 'results4' / 'analysis_output1'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = RES_DIR / 'preds_v5_sliding_window_with_mae_iterative_compensation.npy'
PRED_RAW_PATH = RES_DIR / 'preds_v5_sliding_window_with_mae_iterative_compensation_raw.npy'
TRUE_PATH = RES_DIR / 'targets_v5_sliding_window.npy'
MASK_PATH = PRE_DIR / 'solar_masks.npy'

# -----------------------------------------------------------------------------
# Variable definitions
VAR_NAMES = ['u10', 'v10', 'ssrd', 'fdir']
VAR_UNITS = ['m/s', 'm/s', 'W/m²', 'W/m²']
VAR_FULL_EN = ['10m U-wind', '10m V-wind', 'Solar Radiation', 'Direct Radiation']
RAD_INDICES = [2, 3]

# Configure visual settings
sns.set_style('whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',  # For mathematical symbols
    'axes.unicode_minus': False
})


# -----------------------------------------------------------------------------
# Utility functions

def _fix_dims(a: np.ndarray, name: str) -> np.ndarray:
    """Ensure ndarray has dimensions [N,25,29,4]"""
    if a.shape[1:] == (25, 29, 4):
        return a
    if a.shape[1:] == (29, 4, 25):
        return a.transpose(0, 3, 1, 2)
    if a.shape[1:] == (4, 25, 29):
        return a.transpose(0, 2, 3, 1)
    raise ValueError(f"Unsupported dimensions for {name}: {a.shape}")


def _day_mask_extract(frame: np.ndarray, mask: np.ndarray, channel: int):
    """Extract daytime pixels: frame (H,W,C), mask (H,W) -> returns 1D array"""
    return frame[:, :, channel][mask > 0]


# -----------------------------------------------------------------------------
# Data loading

def load_data():
    preds_corr = _fix_dims(np.load(PRED_PATH), 'pred_corr')
    preds_raw = _fix_dims(np.load(PRED_RAW_PATH), 'pred_raw')
    targets = _fix_dims(np.load(TRUE_PATH), 'targets')

    masks = np.load(MASK_PATH)
    if masks.ndim == 3 and masks.shape[0] != targets.shape[0]:
        # Align with number of targets
        if masks.shape[0] > targets.shape[0]:
            masks = masks[:targets.shape[0]]
        else:
            last = masks[-1:]
            masks = np.vstack([masks, np.repeat(last, targets.shape[0] - masks.shape[0], axis=0)])
    print('[INFO] Data shapes:', preds_corr.shape, preds_raw.shape, targets.shape, masks.shape)
    return preds_corr, preds_raw, targets, masks


# -----------------------------------------------------------------------------
# Statistics & Metrics

def calc_stats(targets, masks):
    """Return dictionary stats[var] / stats[var+'_day']"""
    stats = {}
    for i, v in enumerate(VAR_NAMES):
        all_val = targets[..., i].reshape(-1)
        stats[v] = {
            'mean': all_val.mean(),
            'std': all_val.std(),
            'min': all_val.min(),
            'max': all_val.max()
        }
        if i in RAD_INDICES:
            day_vals = np.concatenate([_day_mask_extract(targets[j], masks[j], i) for j in range(len(targets))])
            stats[v + '_day'] = {
                'mean': day_vals.mean(),
                'std': day_vals.std(),
                'min': day_vals.min(),
                'max': day_vals.max()
            }
    return stats


def safe_acc(mae, ref):
    return max(0., (1 - mae / (abs(ref) + 1e-8)) * 100)


def calc_accuracy(pred, true, masks, stats):
    res = {}
    for i, v in enumerate(VAR_NAMES):
        p = pred[..., i].reshape(-1)
        t = true[..., i].reshape(-1)
        mae = np.mean(np.abs(p - t))
        rmse = np.sqrt(np.mean((p - t) ** 2))
        bias = (p - t).mean()
        corr = np.corrcoef(p, t)[0, 1] if p.size > 1 else 0.
        r2 = r2_score(t, p) if p.size > 1 else 0.
        rel_acc = safe_acc(mae, stats[v]['mean'])
        norm_acc = safe_acc(rmse, stats[v]['std'])
        res[v] = {'MAE': mae, 'RMSE': rmse, 'Bias': bias, 'Corr': corr, 'R2': r2,
                  'rel_acc': rel_acc, 'norm_acc': norm_acc}
        if i in RAD_INDICES:
            day_p = np.concatenate([_day_mask_extract(pred[j], masks[j], i) for j in range(len(pred))])
            day_t = np.concatenate([_day_mask_extract(true[j], masks[j], i) for j in range(len(pred))])
            d_mae = np.mean(np.abs(day_p - day_t))
            res[v + '_day'] = {'MAE': d_mae, 'rel_acc': safe_acc(d_mae, stats[v + '_day']['mean'])}
    return res


# -----------------------------------------------------------------------------
# Visualization

def scatter_group(pred_raw, pred_corr, true, masks, indices, group_name):
    rows = 2;
    cols = len(indices)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 8), facecolor='white')
    if cols == 1: axes = axes.reshape(rows, 1)

    samples = pred_raw.shape[0]
    for c_idx, idx in enumerate(indices):
        for r_idx, (p, title) in enumerate([(pred_raw, 'Raw Prediction'), (pred_corr, 'Corrected Prediction')]):
            ax = axes[r_idx, c_idx]
            if idx in RAD_INDICES:
                p_flat = np.concatenate([_day_mask_extract(p[j], masks[j], idx) for j in range(samples)])
                t_flat = np.concatenate([_day_mask_extract(true[j], masks[j], idx) for j in range(samples)])
            else:
                p_flat = p[..., idx].reshape(-1)
                t_flat = true[..., idx].reshape(-1)
            n = min(5000, len(p_flat))
            sel = np.random.choice(len(p_flat), n, replace=False)
            ax.scatter(t_flat[sel], p_flat[sel], s=8, alpha=.5)
            lim_min, lim_max = min(t_flat.min(), p_flat.min()), max(t_flat.max(), p_flat.max())
            ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k:', lw=1)
            ax.set_title(f"{VAR_FULL_EN[idx]} - {title}", fontname='Times New Roman')
            ax.set_xlabel('True Value', fontname='Times New Roman')
            ax.set_ylabel('Predicted Value', fontname='Times New Roman')

            # Set tick labels to Times New Roman
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontname('Times New Roman')
                label.set_fontsize(10)

    plt.tight_layout()
    out = OUTPUT_DIR / f'{group_name}_scatter_comparison.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close();
    print('[SAVE]', out)


def time_series(pred_raw, pred_corr, true):
    n = min(100, true.shape[0])
    t = np.arange(n)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor='white')
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        tr = true[:n, :, :, i].mean(axis=(1, 2))
        pr = pred_raw[:n, :, :, i].mean(axis=(1, 2))
        pc = pred_corr[:n, :, :, i].mean(axis=(1, 2))
        ax.plot(t, tr, 'k-', label='True')
        ax.plot(t, pr, '--', label='Raw Prediction')
        ax.plot(t, pc, '--', label='Corrected Prediction')
        ax.set_title(VAR_FULL_EN[i], fontname='Times New Roman')
        ax.set_xlabel('Time Step', fontname='Times New Roman')
        ax.set_ylabel(VAR_UNITS[i], fontname='Times New Roman')
        ax.grid(alpha=.3)

        # Set fonts for all text elements
        for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
                     ax.get_xticklabels() + ax.get_yticklabels()):
            item.set_fontname('Times New Roman')

        if i == 0:
            leg = ax.legend(ncol=3)
            for text in leg.get_texts():
                text.set_fontname('Times New Roman')

    plt.tight_layout()
    out = OUTPUT_DIR / 'timeseries_comparison.png'
    plt.savefig(out, dpi=300, bbox_inches='tight');
    plt.close();
    print('[SAVE]', out)


# -----------------------------------------------------------------------------
# Main workflow

def main():
    pc, pr, tg, mk = load_data()
    stats = calc_stats(tg, mk)
    acc_raw = calc_accuracy(pr, tg, mk, stats)
    acc_corr = calc_accuracy(pc, tg, mk, stats)

    # Generate visualizations
    time_series(pr, pc, tg)
    scatter_group(pr, pc, tg, mk, [0, 1], 'wind')
    scatter_group(pr, pc, tg, mk, [2, 3], 'radiation')

    # Accuracy comparison bar chart
    labels = [f'{v}\n({VAR_FULL_EN[i]})' for i, v in enumerate(VAR_NAMES)]
    x = np.arange(len(VAR_NAMES));
    width = .35
    raw_acc = [acc_raw[v]['rel_acc'] for v in VAR_NAMES]
    corr_acc = [acc_corr[v]['rel_acc'] for v in VAR_NAMES]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - width / 2, raw_acc, width, label='Raw')
    ax.bar(x + width / 2, corr_acc, width, label='Corrected')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontname='Times New Roman')
    ax.set_ylabel('Relative Accuracy (%)', fontname='Times New Roman')

    # Set all text elements to Times New Roman
    for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
                 ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontname('Times New Roman')

    leg = ax.legend()
    for text in leg.get_texts():
        text.set_fontname('Times New Roman')

    ax.set_title('Relative Accuracy Comparison', fontname='Times New Roman')
    ax.grid(alpha=.3)

    out = OUTPUT_DIR / 'accuracy_comparison.png'
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    print('[SAVE]', out)

    # Text report
    rep = OUTPUT_DIR / 'accuracy_report.txt'
    with rep.open('w', encoding='utf-8') as f:
        f.write('Detailed Accuracy Report\nGenerated at ' + datetime.now().isoformat() + '\n\n')
        f.write('Variable\tRaw Accuracy (%)\tCorrected Accuracy (%)\tImprovement\n')
        f.write('-' * 60 + '\n')
        for v in VAR_NAMES:
            raw = acc_raw[v]['rel_acc']
            corr = acc_corr[v]['rel_acc']
            imp = corr - raw
            f.write(f"{v}\t{raw:.2f}\t{corr:.2f}\t{imp:+.2f}\n")

        f.write('\nDetailed Metrics:\n')
        f.write('=' * 60 + '\n')
        for v in VAR_NAMES:
            f.write(f"\n[{v}] - Raw Prediction:\n")
            for metric, value in acc_raw[v].items():
                if metric not in ['rel_acc', 'norm_acc']:
                    f.write(f"  {metric}: {value:.4f}\n")

            f.write(f"\n[{v}] - Corrected Prediction:\n")
            for metric, value in acc_corr[v].items():
                if metric not in ['rel_acc', 'norm_acc']:
                    f.write(f"  {metric}: {value:.4f}\n")

            if v in ['ssrd', 'fdir']:
                f.write(f"\n[{v}] Daytime Only - Raw Prediction:\n")
                f.write(f"  MAE: {acc_raw[v + '_day']['MAE']:.4f}\n")
                f.write(f"\n[{v}] Daytime Only - Corrected Prediction:\n")
                f.write(f"  MAE: {acc_corr[v + '_day']['MAE']:.4f}\n")
    print('[SAVE]', rep)


if __name__ == '__main__':
    main()
