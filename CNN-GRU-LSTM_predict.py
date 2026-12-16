# =========================================================
#  CNN-GRU-LSTM 预测脚本（含反标准化、物理约束开关）
# =========================================================
import os, time, warnings
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ----------- 路径 / 设备 -----------
DEVICE      = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda")
MODEL_PATH  = "./cnn_gru_lstm_weather_model_final.pth"   # 训练脚本保存的最终模型
DATA_DIR    = "./preprocessed_v5_sliding"
RESULT_DIR  = "./prediction_results"
os.makedirs(RESULT_DIR, exist_ok=True)

# ----------- 固定参数 -----------
SEQ_LEN        = 6
RAD_INDICES    = [2, 3]
USE_PHYSICS    = False     # True → 夜间像元强制 -2
USE_COMPENSATOR= False     # True → 加误差补偿（若保存了）
VAR_NAMES      = ['u10', 'v10', 'ssrd', 'fdir']
VAR_UNITS      = ['m/s', 'm/s', 'J/m²', 'J/m²']

# ----------- 导入模型 -----------
from model.CNN_GRU_LSTM import CNNGRULSTMWeatherModel

# =========================================================
#  数据集（☑ mask 对齐 Y；返回 idx 供保存）
# =========================================================
class SlidingWindowDataset(Dataset):
    def __init__(self, split):
        print(f"加载 {split} 数据 …")
        self.X     = np.load(f"{DATA_DIR}/X_{split}.npy").astype(np.float32)
        self.Y     = np.load(f"{DATA_DIR}/Y_{split}.npy").astype(np.float32)
        self.masks = np.load(f"{DATA_DIR}/solar_masks.npy").astype(np.float32)

        # 对齐长度
        if len(self.masks) < len(self.Y):
            rep = len(self.Y) - len(self.masks)
            self.masks = np.concatenate([self.masks,
                                         np.tile(self.masks[-1:], (rep,1,1))])

        # 标准化参数
        scaler = np.load(f"{DATA_DIR}/scalers.npz", allow_pickle=True)
        main   = scaler["main_params"].item()
        self.day_means, self.day_stds     = main["day_means"], main["day_stds"]
        self.non_means, self.non_stds     = main["non_rad_means"], main["non_rad_stds"]
        self.rad_idx, self.non_idx        = main["rad_indices"], main["non_rad_indices"]

        print(f"X: {self.X.shape} | Y: {self.Y.shape} | mask: {self.masks.shape}")

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.Y[idx]
        mask = self.masks[min(idx+SEQ_LEN, len(self.masks)-1)]   # ★ 对齐目标帧
        x = np.transpose(x, (3,0,1,2))   # [C,T,H,W]
        y = np.transpose(y, (2,0,1))     # [C,H,W]
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.from_numpy(mask), torch.tensor(idx, dtype=torch.int32))

    # ---------- 反标准化 ----------
    def denorm(self, arr):
        if torch.is_tensor(arr): arr = arr.cpu().numpy()
        out = arr.copy()
        for i in range(min(arr.shape[1], len(VAR_NAMES))):
            if i in self.rad_idx:
                out[:,i] = arr[:,i] * self.day_stds[i]  + self.day_means[i]
            else:
                out[:,i] = arr[:,i] * self.non_stds[i]  + self.non_means[i]
        return out

# =========================================================
#  物理约束
# =========================================================
def apply_physics(pred, mask, rad_idx=RAD_INDICES, night_val=-2.0):
    if len(pred.shape) > 4:         # (B,T,C,H,W) → (B,C,H,W)
        B = pred.size(0)
        pred = pred.reshape(B, -1, pred.size(-2), pred.size(-1))
    mask = mask.unsqueeze(1)        # [B,1,H,W]
    for c in rad_idx:
        pred[:,c:c+1] = torch.where(mask>0, pred[:,c:c+1], night_val)
    return pred

# =========================================================
#  误差补偿器（仅读取，不更新）
# =========================================================
class MAERadiationErrorCompensator:
    def __init__(self, info):
        self.stages = info["compensation_stages"] if info else []
        self.rad_idx= [2,3]
    def apply(self, pred, mask):
        if not self.stages: return pred
        mask = mask.unsqueeze(1)
        out  = pred.clone()
        for c in self.rad_idx:
            bias = sum(stage.get(c,0) for stage in self.stages)
            if bias!=0: out[:,c:c+1] = pred[:,c:c+1] - bias*mask
        return out

# =========================================================
#  评估（与 COA 版一致）
# =========================================================
def metrics_denorm(pred, tgt, mask, ds):
    if torch.is_tensor(pred): pred = pred.cpu().numpy()
    if torch.is_tensor(tgt):  tgt  = tgt.cpu().numpy()
    if torch.is_tensor(mask): mask = mask.cpu().numpy()

    pred_d = ds.denorm(pred)
    tgt_d  = ds.denorm(tgt)

    res = []
    for i,name in enumerate(VAR_NAMES):
        p = pred_d[:,i].ravel(); t = tgt_d[:,i].ravel()
        if i in RAD_INDICES:
            m = mask.ravel()>0
            p,t = p[m], t[m]
        valid = ~(np.isnan(p)|np.isnan(t)|np.isinf(p)|np.isinf(t))
        p,t = p[valid], t[valid]
        if len(p)==0: mae=rmse=r2=corr=bias=mape=0
        else:
            mae = mean_absolute_error(t,p)
            rmse= np.sqrt(mean_squared_error(t,p))
            r2  = r2_score(t,p)
            corr= pearsonr(t,p)[0] if len(p)>1 else 0
            bias= np.mean(p-t)
            mape= np.mean(np.abs((t-p)/(t+1e-8)))*100
        res.append(dict(Variable=name.upper(), MAE=mae, RMSE=rmse,
                        R2_Score=r2, Correlation=corr, Bias=bias,
                        MAPE_Percent=mape, Units=VAR_UNITS[i],
                        Data_Type="daytime_only" if i in RAD_INDICES else "all_data",
                        N_Samples=len(p)))
    return res, pred_d, tgt_d

# =========================================================
#  预测主函数
# =========================================================
def predict():
    print("🚀 CNN-GRU-LSTM 预测启动")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    cfg  = ckpt["model_config"]

    model = CNNGRULSTMWeatherModel(**cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("✅ 模型加载完成")

    compensator = MAERadiationErrorCompensator(ckpt.get("error_compensator"))

    ds = SlidingWindowDataset("test")
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4,
                    pin_memory=True, drop_last=False)

    P,T,M,IDX = [],[],[],[]
    t0=time.time()
    with torch.no_grad():
        for x,y,mask,idx in tqdm(dl, desc="推理中"):
            x,y,mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            pred = model(x)
            if USE_PHYSICS:
                pred = apply_physics(pred, mask)
            if USE_COMPENSATOR:
                pred = compensator.apply(pred, mask)
            P.append(pred.cpu()); T.append(y.cpu()); M.append(mask.cpu()); IDX.extend(idx.numpy())
    P = torch.cat(P); T = torch.cat(T); M = torch.cat(M)
    print(f"✅ 推理完成，用时 {time.time()-t0:.1f}s")

    # -------- 评估 --------
    metrics, P_den, T_den = metrics_denorm(P,T,M,ds)
    df = pd.DataFrame(metrics)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv = f"{RESULT_DIR}/cnn_gru_lstm_metrics_{ts}.csv"
    df.to_csv(csv, index=False, float_format="%.6f")
    print(f"📄 评估结果保存到 {csv}")

    # （可选）保存 npy
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_pred_raw_{ts}.npy",  P.numpy())
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_tgt_raw_{ts}.npy",   T.numpy())
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_pred_den_{ts}.npy",  P_den)
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_tgt_den_{ts}.npy",   T_den)
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_mask_{ts}.npy",      M.numpy())
    np.save(f"{RESULT_DIR}/cnn_gru_lstm_idx_{ts}.npy",       np.array(IDX))
    print("💾 预测数组已保存")

    # 打印简要结果
    for _,row in df.iterrows():
        print(f"{row['Variable']:>4}: MAE={row['MAE']:.3f} {row['Units']}, "
              f"RMSE={row['RMSE']:.3f}, R²={row['R2_Score']:.3f}")

if __name__ == "__main__":
    predict()
