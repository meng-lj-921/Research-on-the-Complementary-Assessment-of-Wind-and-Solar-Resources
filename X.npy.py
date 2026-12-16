import os                              # 操作系统接口（路径拼接、目录创建等）
import numpy as np                    # 数值计算库，用于数组操作与统计
import xarray as xr                   # 多维标注数组库，用于读取 NetCDF 格式的 ERA5 数据
import pandas as pd                   # 数据处理库，用于时间序列校验
from scipy import ndimage             # 科学计算中的图像处理模块（高斯平滑）
from sklearn.model_selection import train_test_split  # 数据集分割（当前未直接调用，预留接口）
from pysolar.solar import get_altitude  # 计算指定时刻、经纬度处的太阳高度角
import pytz                           # 时区处理库
from datetime import datetime, timedelta  # 日期时间操作与时间增量
from pytz import timezone             # 时区对象（用于 UTC ↔ 北京时间转换）
from tqdm import tqdm                 # 进度条，直观展示滑动窗口生成进度

# ----------------- 配置参数 -----------------
months = [f"{i:02d}" for i in range(1, 13)]    # 生成 01~12 月份字符串列表，用于遍历加载各月数据
era5_base_path    = r"D:\project1\ERA5"         # ERA5 原始 NetCDF 数据的根目录
features_base_path = r"D:\project1\features"   # 预提取的时频特征（STFT/Morlet）的根目录
window_size        = 6                          # 滑动窗口大小：用过去 6 个时刻预测下一时刻
prediction_horizon = 1                          # 预测步长：预测未来 1 个时刻
output_dir = "./preprocessed_v5_sliding"        # 预处理结果保存目录（滑动窗口版本）
os.makedirs(output_dir, exist_ok=True)          # 目录不存在时自动创建，exist_ok 避免已存在时报错


# ----------------- 改进的太阳辐射计算模块 -----------------
class SolarRadiationCalculator:
    """
    太阳辐射掩码计算器：
    利用 pysolar 逐格点计算太阳高度角，生成白昼/夜间二值掩码。
    为避免逐帧实时计算的高延迟，在初始化时一次性预计算所有时间点的掩码并缓存。
    """
    def __init__(self, lats, lons, base_time, total_hours):
        # 构造经纬度网格，lon_grid[i,j] 和 lat_grid[i,j] 分别存储第(i,j)格点的经纬度
        self.lon_grid, self.lat_grid = np.meshgrid(lons, lats)

        # 将 base_time 统一转换为 UTC，确保后续太阳角计算基准时区一致
        self.base_time = base_time.astimezone(pytz.UTC)

        # 计算研究区域内的有效格点布尔掩码（只对目标经纬度范围内的格点计算太阳角）
        self.valid_points  = self._calculate_valid_points(lats, lons)
        self.total_points  = np.sum(self.valid_points)   # 有效格点总数，用于比例统计

        # 生成从 base_time 开始的逐小时时间序列（长度 = total_hours）
        self.time_array = [base_time + timedelta(hours=i) for i in range(total_hours)]

        print(f"[Solar] 时间范围: {self.time_array[0]} ~ {self.time_array[-1]}")
        print(f"[Solar] 处理区域纬度范围: {np.min(lats):.2f} ~ {np.max(lats):.2f}°N")
        print(f"[Solar] 处理区域经度范围: {np.min(lons):.2f} ~ {np.max(lons):.2f}°E")
        print(f"[Solar] 有效网格点数量: {self.total_points}/{self.lat_grid.size}")

        # 一次性预计算所有时刻的太阳掩码并缓存为数组，避免后续重复调用 pysolar
        self.all_solar_masks = self._precalculate_solar_masks(total_hours)

    def _calculate_valid_points(self, lats, lons):
        """计算有效地理范围（研究区）的格点布尔掩码，True 表示该格点在研究区内"""
        lat_mask = (np.min(lats) <= self.lat_grid) & (self.lat_grid <= np.max(lats))  # 纬度筛选（24°N-30°N）
        lon_mask = (np.min(lons) <= self.lon_grid) & (self.lon_grid <= np.max(lons))  # 经度筛选（103°E-110°E）
        return lat_mask & lon_mask   # 两个条件均满足的格点才是有效格点

    def _precalculate_solar_masks(self, total_hours):
        """对所有时间点逐一计算太阳掩码，并堆叠为三维数组 [T, H, W]"""
        print("[Solar] 预计算所有时间点的太阳掩码...")
        all_masks = []

        for h in range(total_hours):
            all_masks.append(self._calculate_solar_mask(h))   # 逐小时计算
            if h % 100 == 0:
                print(f"[Solar] 已计算 {h}/{total_hours} 个时间点的太阳掩码")  # 每 100 步打印进度

        return np.stack(all_masks)   # [T, H, W]，float32，0=夜间，1=白天

    def _calculate_solar_mask(self, dt_idx):
        """
        计算单个时刻的白昼掩码：
        对研究区内每个格点调用 pysolar 计算太阳高度角，>0° 为白天，否则为夜间。
        """
        utc_time   = self.base_time + timedelta(hours=int(dt_idx))  # 当前时刻的 UTC 时间
        solar_mask = np.zeros_like(self.lat_grid, dtype=np.float32)  # 初始化掩码全为 0（夜间）

        for i, j in np.argwhere(self.valid_points):   # 仅遍历有效格点，跳过研究区外的格点
            lat = self.lat_grid[i, j]
            lon = self.lon_grid[i, j]
            try:
                alt = get_altitude(lat, lon, utc_time)          # 计算太阳高度角（度）
                solar_mask[i, j] = 1.0 if alt > 0 else 0.0     # 高度角 > 0 表示太阳在地平线以上（白天）
            except Exception as e:
                solar_mask[i, j] = 0.0   # 计算异常时保守处理，视为夜间

        return solar_mask

    def get_solar_mask(self, dt_idx):
        """
        读取预计算缓存中第 dt_idx 个时刻的太阳掩码。
        每 6 小时输出一次调试信息（北京时间、有效日照比例），方便排查时区对齐问题。
        """
        if 0 <= dt_idx < len(self.all_solar_masks):
            mask = self.all_solar_masks[dt_idx]   # 从缓存读取，无需重新计算

            if dt_idx % 6 == 0:    # 每 6 小时打印一次调试信息，避免日志过多
                utc_time     = self.base_time + timedelta(hours=int(dt_idx))
                beijing_time = utc_time.astimezone(timezone('Asia/Shanghai'))  # 转为北京时间便于人工核查
                valid_count  = np.sum(mask)

                print(f"\n=== 北京时间 {beijing_time.strftime('%Y-%m-%d %H:%M')} ===")
                print(f"UTC时间 {utc_time.strftime('%Y-%m-%d %H:%M')}")
                print(f"有效日照比例: {valid_count / self.total_points:.1%}")

            return mask
        else:
            # 索引越界时返回全零掩码（全夜间），并给出警告
            print(f"[警告] 索引 {dt_idx} 超出预计算掩码范围 (0-{len(self.all_solar_masks) - 1})")
            return np.zeros_like(self.lat_grid, dtype=np.float32)


# ----------------- 特征处理函数 -----------------
def process_features(ds_features, n_timesteps):
    """
    融合 STFT 与 Morlet 小波两种时频特征：
    优先使用 STFT，当 STFT 幅值异常过大（>1e6）时用 Morlet 替换；
    当 Morlet 幅值异常（>1e5）时再回退到 STFT。
    最终返回形状 [T, H, W, 8]（4个变量 × 2种特征）。
    """
    var_pairs = [
        ('u10_STFT', 'u10_Morlet'),    # 纬向风速 u10 的两种时频特征
        ('v10_STFT', 'v10_Morlet'),    # 经向风速 v10 的两种时频特征
        ('ssrd_STFT', 'ssrd_Morlet'),  # 地表太阳辐射下行 ssrd 的两种时频特征
        ('fdir_STFT', 'fdir_Morlet')   # 直接辐射 fdir 的两种时频特征
    ]

    features = []
    for stft_var, morlet_var in var_pairs:
        stft   = ds_features[stft_var].values    # 读取 STFT 特征
        morlet = ds_features[morlet_var].values  # 读取 Morlet 特征

        # 若特征为 2D（静态特征，无时间维），则沿时间轴复制 n_timesteps 次以对齐时序
        if stft.ndim == 2:
            stft = np.tile(stft, (n_timesteps, 1, 1))
        if morlet.ndim == 2:
            morlet = np.tile(morlet, (n_timesteps, 1, 1))

        # 特征融合：STFT 幅值过大时用 Morlet 替换（降低异常值干扰）
        merged = np.where(np.abs(stft)   > 1e6, morlet, stft)    # |STFT| > 1e6 → 用 Morlet
        merged = np.where(np.abs(morlet) > 1e5, stft,   merged)  # |Morlet| > 1e5 → 回退 STFT
        features.append(merged)

    # 堆叠所有变量特征并处理 NaN（替换为 0，防止后续归一化出错）
    return np.nan_to_num(np.stack(features, axis=-1), nan=0)  # [T, H, W, 4]


# ----------------- 改进的归一化模块 -----------------
class ImprovedRadiationScaler:
    """
    分通道归一化器：
    - 非辐射通道（风速）：对全时段数据做标准 Z-score 归一化
    - 辐射通道（ssrd/fdir）：仅对白天正值数据做 Z-score，夜间值统一置为 -2.0（特殊哨兵值）
    区分白天/夜间处理是为了避免夜间大量零值拉低均值、压缩有效量程。
    """
    def __init__(self, rad_indices=(2, 3)):
        """
        参数:
            rad_indices: 辐射通道的索引列表（默认 2=ssrd, 3=fdir）
        """
        self.rad_indices     = rad_indices   # 辐射通道索引
        self.non_rad_indices = []            # 非辐射通道索引（fit 时自动计算）
        self.day_means       = None          # 辐射通道白天数据的均值（用于归一化）
        self.day_stds        = None          # 辐射通道白天数据的标准差
        self.non_rad_means   = None          # 非辐射通道全局均值
        self.non_rad_stds    = None          # 非辐射通道全局标准差
        self.params          = {}            # 所有参数的字典，方便序列化保存

    def fit(self, data, solar_masks):
        """
        拟合归一化参数：
        - 非辐射通道：使用全局均值和标准差
        - 辐射通道：仅使用白天（mask>0）且辐射值>0的数据点统计均值和标准差

        参数:
            data        : [T, H, W, C]，原始物理量数据
            solar_masks : [T, H, W]，白昼掩码（>0 为白天，=0 为夜间）
        """
        n_channels = data.shape[-1]

        # 初始化各统计量数组
        self.day_means     = np.zeros(n_channels)
        self.day_stds      = np.zeros(n_channels)
        self.non_rad_means = np.zeros(n_channels)
        self.non_rad_stds  = np.zeros(n_channels)

        # 除辐射通道外，其余均为非辐射通道
        self.non_rad_indices = [i for i in range(n_channels) if i not in self.rad_indices]

        # ── 非辐射通道（风速）：全局 Z-score ──
        for c in self.non_rad_indices:
            channel_data = data[..., c].flatten()                  # 展平为一维
            valid_data   = channel_data[~np.isnan(channel_data)]   # 过滤 NaN
            self.non_rad_means[c] = np.mean(valid_data)
            self.non_rad_stds[c]  = np.std(valid_data)
            print(f"[归一化] 非辐射通道{c}: 均值={self.non_rad_means[c]:.4f}, 标准差={self.non_rad_stds[c]:.4f}")

        # ── 辐射通道（ssrd/fdir）：仅对白天正值数据统计 ──
        for c in self.rad_indices:
            channel_data = data[..., c]

            valid_mask   = solar_masks > 0          # 白昼区域掩码 [T, H, W]
            value_mask   = channel_data > 0         # 辐射正值掩码（排除夜间填充零）
            combined_mask = valid_mask & value_mask  # 白昼且有正值：真正有效的辐射数据点

            day_values = channel_data[combined_mask]  # 提取所有满足条件的数据点（一维）

            if len(day_values) > 0:
                self.day_means[c] = np.mean(day_values)
                self.day_stds[c]  = np.std(day_values)
                print(
                    f"[归一化] 辐射通道{c}: 白天均值={self.day_means[c]:.4f}, "
                    f"标准差={self.day_stds[c]:.4f}, 样本数={len(day_values)}")
            else:
                # 极端情况（如测试数据无白天）：设置无效参数并警告
                print(f"[警告] 通道{c}没有有效的白天数据点！")
                self.day_means[c] = 0
                self.day_stds[c]  = 1   # 标准差设为 1 防止后续除以 0

        # 将所有参数打包存入字典，方便后续 get_params() / set_params() 序列化
        self.params = {
            'day_means':       self.day_means,
            'day_stds':        self.day_stds,
            'non_rad_means':   self.non_rad_means,
            'non_rad_stds':    self.non_rad_stds,
            'rad_indices':     self.rad_indices,
            'non_rad_indices': self.non_rad_indices
        }

        return self   # 返回 self 支持链式调用：scaler.fit(...).transform(...)

    def transform(self, data, solar_masks):
        """
        应用归一化变换：
        - 非辐射通道：全局 Z-score
        - 辐射通道：白天数据 Z-score；夜间统一置为哨兵值 -2.0

        参数:
            data        : [T, H, W, C]
            solar_masks : [T, H, W]
        返回:
            transformed : [T, H, W, C]，归一化后的数据
        """
        transformed = np.zeros_like(data)

        # 非辐射通道：全局标准化
        for c in self.non_rad_indices:
            transformed[..., c] = (data[..., c] - self.non_rad_means[c]) / self.non_rad_stds[c]

        # 辐射通道：区分白天（归一化）和夜间（置哨兵值）
        for c in self.rad_indices:
            day_mask    = solar_masks > 0   # 白昼布尔掩码 [T, H, W]
            night_value = -2.0              # 夜间哨兵值，区别于合理的归一化结果（通常在 [-2,3] 附近）

            transformed[..., c] = night_value   # 先将所有值初始化为夜间哨兵

            # 提取白天数据并归一化
            day_data           = np.zeros_like(data[..., c])
            day_data[day_mask] = data[day_mask, c]             # 仅赋值白天格点
            normalized_day     = (day_data - self.day_means[c]) / self.day_stds[c]

            # 将白天归一化结果覆盖回 transformed，夜间格点保持 night_value
            transformed[day_mask, c] = normalized_day[day_mask]

            # 对白天中的异常极小值做截断，防止极端负值混入夜间哨兵区间
            is_negative = (transformed[..., c] < night_value) & day_mask
            transformed[is_negative, c] = night_value

        return transformed

    def inverse_transform(self, normalized_data, solar_masks):
        """
        反归一化：将归一化数据还原到物理量纲。
        - 非辐射通道：直接反 Z-score
        - 辐射通道：白天有效值（> -1.9）反 Z-score 后 clip 到非负；夜间置为 0

        参数:
            normalized_data : 归一化后的数据，形状任意但最后一维为通道
            solar_masks     : [T, H, W] 白昼掩码
        返回:
            original_shaped : 与 normalized_data 同形状，物理量纲数据
        """
        original_shaped = np.zeros_like(normalized_data)

        # 非辐射通道：标准反归一化
        for c in self.non_rad_indices:
            original_shaped[..., c] = normalized_data[..., c] * self.non_rad_stds[c] + self.non_rad_means[c]

        # 辐射通道：区分白天有效值和夜间哨兵
        for c in self.rad_indices:
            original_shaped[..., c] = 0   # 默认全 0（夜间辐射为 0 符合物理）

            day_mask = solar_masks > 0
            day_data = normalized_data[day_mask, c]   # 提取白天格点的归一化值

            # 哨兵判断：归一化值 > -1.9 为真实白天数据（-2.0 是夜间哨兵，留 0.1 裕量应对浮点误差）
            valid_day = day_data > -1.9

            if np.any(valid_day):
                denorm_day           = np.zeros_like(day_data)
                denorm_day[valid_day] = day_data[valid_day] * self.day_stds[c] + self.day_means[c]  # 反 Z-score
                denorm_day           = np.clip(denorm_day, 0, None)   # 辐射物理量为非负，截断负值

                # 将反归一化的白天格点值写回结果数组
                temp               = np.zeros_like(original_shaped[..., c])
                temp[day_mask]     = denorm_day
                original_shaped[day_mask, c] = temp[day_mask]

        return original_shaped

    def get_params(self):
        """返回所有拟合参数字典，供 np.savez 序列化保存"""
        return self.params

    def set_params(self, params):
        """从字典恢复归一化参数（用于加载已保存的 scaler）"""
        self.day_means       = params['day_means']
        self.day_stds        = params['day_stds']
        self.non_rad_means   = params['non_rad_means']
        self.non_rad_stds    = params['non_rad_stds']
        self.rad_indices     = params['rad_indices']
        self.non_rad_indices = params['non_rad_indices']
        self.params = params


# ----------------- ERA5 数据处理流程 -----------------
def process_era5_data(ds_instant, ds_accum, solar_calculator):
    """
    将原始 ERA5 瞬时场（u10/v10）和累积场（ssrd/fdir）转换为可用于训练的物理量：
    - 风速：直接从瞬时数据读取（去掉第一个时刻以对齐累积量差分后的长度）
    - 辐射：累积量差分转瞬时通量 → 太阳掩码过滤夜间 → 物理限幅 → 高斯平滑

    返回:
        main_data   : [T, H, W, 4]，u10/v10/ssrd/fdir 物理量
        solar_masks : [T, H, W]，白昼掩码（来自 ssrd 的时间对齐掩码）
    """
    def process_radiation(data_array, solar_calculator, var_name):
        """
        将累积辐射量转换为瞬时通量，并施加物理约束：
        1. 差分：inst[i] = (accum[i+1] - accum[i]) / 3600（W/m²）
        2. 太阳掩码：inst[i] 对应区间 [i, i+1] 的平均，使用终点时刻 i+1 的太阳角判断白天
        3. 夜间置 0、物理限幅（ssrd≤1367, fdir≤1000）、高斯平滑
        """
        # 累积量相邻时刻作差再除以 3600s，得到平均瞬时功率密度（W/m²）
        inst_flux = (data_array[1:] - data_array[:-1]) / 3600.0

        print(f"\n[{var_name}时间对齐检查]")
        print(f"  原始累积数据长度: {len(data_array)}")
        print(f"  转换后瞬时数据长度: {len(inst_flux)}")

        # ⚠️ 关键：inst_flux[i] 代表时间区间 [i, i+1] 的平均通量，
        # 应用终点时刻 i+1 的太阳高度角判断该区间是否为白天（更保守、物理上更准确）
        solar_masks = []

        for i in range(len(inst_flux)):
            mask = solar_calculator.get_solar_mask(i + 1)   # 使用区间终点时刻 i+1 的掩码
            solar_masks.append(mask)

            # 详细打印前 5 个时间点的对齐信息，方便人工验证时区是否正确
            if i < 5:
                time_utc     = solar_calculator.base_time + timedelta(hours=i + 1)
                beijing_time = time_utc.astimezone(timezone('Asia/Shanghai'))
                day_pixels   = np.sum(mask > 0)
                flux_sample  = inst_flux[i, 12, 14]   # 取空间中心点作为样本值

                print(f"  时间点{i + 1}: UTC{time_utc.strftime('%H:%M')} 北京{beijing_time.strftime('%H:%M')} "
                      f"白天像素{day_pixels} {var_name}={flux_sample:.3f}")

        solar_masks = np.stack(solar_masks)   # [T, H, W]

        print(f"  掩码数组形状: {solar_masks.shape}")
        print(f"  瞬时数据形状: {inst_flux.shape}")

        # 物理约束 1：夜间辐射强制置 0（where 保留白天值，夜间覆盖为 0）
        inst_flux_masked = np.where(solar_masks > 0, inst_flux, 0.0)

        positive_before = np.sum(inst_flux > 0)
        positive_after  = np.sum(inst_flux_masked > 0)
        print(f"  正值像素: 处理前{positive_before} -> 处理后{positive_after}")

        # 物理约束 2：按变量物理上限限幅（太阳常数 1367 W/m² / 直射上限 1000 W/m²）
        if var_name == 'ssrd':
            inst_flux_masked = np.clip(inst_flux_masked, 0, 1367)
        elif var_name == 'fdir':
            inst_flux_masked = np.clip(inst_flux_masked, 0, 1000)

        # 高斯空间平滑（sigma=0.8）：减小格点间噪声，使空间场更连续
        smoothed = ndimage.gaussian_filter(inst_flux_masked, sigma=0.8)

        # 平滑可能将夜间边界处的值拉为微小正数，再次强制夜间置 0
        final_flux = np.where(solar_masks > 0, smoothed, 0.0)

        final_positive = np.sum(final_flux > 0)
        print(f"  最终正值像素: {final_positive}")

        # 统计"有辐射值的白天时刻"数量，验证日间辐射是否被正确保留
        day_timepoints = []
        for t in range(len(final_flux)):
            if np.sum(solar_masks[t] > 0) > 0:       # 该时刻存在白天区域
                day_vals = final_flux[t][solar_masks[t] > 0]
                if np.any(day_vals > 0):
                    day_timepoints.append(t)
        print(f"  有辐射值的白天时刻数: {len(day_timepoints)}/{len(final_flux)}")

        # 诊断：找出白天时刻但辐射全为零的异常情况（可能是差分为负或数据缺失）
        zero_day_timepoints = []
        for t in range(len(final_flux)):
            if np.sum(solar_masks[t] > 0) > 0:
                day_vals = final_flux[t][solar_masks[t] > 0]
                if np.all(day_vals == 0):
                    zero_day_timepoints.append(t)

        if len(zero_day_timepoints) > 0:
            print(f"  ⚠️ {var_name} 零值白天时刻: {zero_day_timepoints[:5]}")
            # 进一步检查原始累积数据，确认是数据问题还是处理问题
            for zt in zero_day_timepoints[:2]:
                if zt + 1 < len(data_array):
                    orig_val = data_array[zt + 1, 12, 14]   # 终点时刻中心格点的累积值
                    prev_val = data_array[zt, 12, 14] if zt > 0 else 0
                    diff_val = orig_val - prev_val
                    print(f"    时刻{zt}: 原始累积={orig_val:.0f}, 差值={diff_val:.3f}")

        return final_flux, solar_masks

    # 风速：瞬时场直接读取，去掉 [0] 使长度与差分后的辐射数据对齐
    u10 = ds_instant['u10'].values[1:]   # [T, H, W]
    v10 = ds_instant['v10'].values[1:]   # [T, H, W]

    # 辐射：从累积量差分得到瞬时通量，同时获取时间对齐的太阳掩码
    ssrd, ssrd_masks = process_radiation(ds_accum['ssrd'].values, solar_calculator, 'ssrd')
    fdir, fdir_masks = process_radiation(ds_accum['fdir'].values, solar_calculator, 'fdir')

    # 校验两个辐射变量的太阳掩码是否一致（差异应为 0，否则说明时间对齐有问题）
    mask_diff = np.sum(np.abs(ssrd_masks - fdir_masks))
    if mask_diff > 0:
        print(f"[警告] ssrd和fdir的太阳掩码不一致，差异点数: {mask_diff}")

    solar_masks = ssrd_masks   # 以 ssrd 的掩码为准（两者理论上完全相同）

    # 将 4 个物理量沿通道维堆叠 → [T, H, W, 4]
    main_data = np.stack([u10, v10, ssrd, fdir], axis=-1)

    # 打印各通道统计摘要，辐射通道额外输出白天比例与非零比例
    for i, name in enumerate(['u10', 'v10', 'ssrd', 'fdir']):
        data    = main_data[..., i]
        mean    = np.mean(data)
        std     = np.std(data)
        min_val = np.min(data)
        max_val = np.max(data)

        if i >= 2:   # 辐射通道（索引 2/3）
            day_mask      = solar_masks > 0
            day_data      = data[day_mask]
            day_ratio     = np.mean(day_mask) if day_mask.size > 0 else 0
            nonzero_ratio = np.mean(day_data > 0) if day_data.size > 0 else 0

            print(f"[统计] {name}: 均值={mean:.4f}, 标准差={std:.4f}, 范围=[{min_val:.4f}, {max_val:.4f}]")
            print(f"        白天比例={day_ratio:.4f}, 白天非零比例={nonzero_ratio:.4f}")
        else:
            print(f"[统计] {name}: 均值={mean:.4f}, 标准差={std:.4f}, 范围=[{min_val:.4f}, {max_val:.4f}]")

    return main_data, solar_masks


def validate_processed_data(main_data, solar_masks, month, solar_calculator):
    """
    验证某月处理后的数据质量：
    - 辐射通道：统计白天时刻总数、全零白天时刻数、白天非零比例，并诊断零值时刻的北京时间
    - 非辐射通道：打印简单范围与均值
    """
    print(f"\n[月份{month}数据质量验证]")

    for i, name in enumerate(['u10', 'v10', 'ssrd', 'fdir']):
        channel_data = main_data[..., i]

        if i >= 2:   # 辐射通道
            day_timepoints      = []    # 存在白天区域的时刻列表
            day_values_all      = []    # 所有白天格点的辐射值（用于统计非零比例）
            zero_day_timepoints = []    # 白天区域辐射全为零的异常时刻

            for t in range(len(solar_masks)):
                mask_t = solar_masks[t]
                if np.sum(mask_t) > 0:   # 当前时刻存在白天区域
                    day_vals = channel_data[t][mask_t > 0]
                    day_values_all.extend(day_vals)
                    day_timepoints.append(t)

                    if np.all(day_vals == 0):
                        zero_day_timepoints.append(t)   # 记录全零白天时刻

            day_values    = np.array(day_values_all)
            non_zero_ratio = np.mean(day_values > 0) if len(day_values) > 0 else 0

            print(f"  {name}:")
            print(f"    白天时刻总数: {len(day_timepoints)}")
            print(f"    全零白天时刻数: {len(zero_day_timepoints)}")
            print(f"    白天数据非零比例: {non_zero_ratio:.4f}")

            if len(day_values) > 0:
                print(f"    白天数据范围: [{day_values.min():.4f}, {day_values.max():.4f}]")
                print(f"    白天数据均值: {day_values.mean():.4f}")

            # 诊断：将零值白天时刻转换为北京时间，便于人工排查数据问题
            if len(zero_day_timepoints) > 0:
                print(f"    ⚠️ 零值白天时刻: {zero_day_timepoints[:10]}")
                for zt in zero_day_timepoints[:3]:
                    base_time    = solar_calculator.base_time + timedelta(hours=zt + 1)
                    beijing_time = base_time.astimezone(timezone('Asia/Shanghai'))
                    print(f"      时刻{zt}: {beijing_time.strftime('%m-%d %H:%M')} (北京时间)")
        else:
            # 非辐射通道（u10/v10）：简单统计即可
            print(f"  {name}: 范围[{channel_data.min():.4f}, {channel_data.max():.4f}], 均值{channel_data.mean():.4f}")


# ----------------- 时间连续性验证 -----------------
def validate_time_series(time_array):
    """
    校验时间序列是否等间距（1 小时步长）。
    若存在缺口，则生成完整的日期范围（补全缺口时刻）并返回，
    确保后续太阳掩码索引与数据时间严格对应。
    """
    times = pd.to_datetime(time_array).tz_localize(pytz.UTC)   # 统一附加 UTC 时区信息
    print(f"[时间验证] 起始时间: {times[0].strftime('%Y-%m-%d %H:%M:%S%z')}")
    print(f"[时间验证] 结束时间: {times[-1].strftime('%Y-%m-%d %H:%M:%S%z')}")

    if len(np.unique(np.diff(times))) > 1:
        # np.diff 结果存在多种间隔，说明时间序列不连续
        full_range = pd.date_range(start=times[0], end=times[-1], freq='H', tz='UTC')
        print(f"[警告] 时间不连续！补全后长度: {len(full_range)}")
        return full_range.to_pydatetime()

    return times.to_pydatetime()   # 时间连续，直接返回 datetime 数组


# =================== 滑动窗口生成器 ===================
class SlidingWindowGenerator:
    """
    滑动窗口数据生成器：
    将连续时序数据 [T, H, W, C] 切分为重叠滑动窗口样本：
      输入：长度为 window_size 的历史窗口
      目标：窗口结束后 prediction_horizon 个时刻的值
    生成的样本数 = T - window_size - prediction_horizon + 1
    """
    def __init__(self, window_size=6, prediction_horizon=1):
        self.window_size        = window_size         # 历史输入窗口长度（时间步数）
        self.prediction_horizon = prediction_horizon  # 预测步长（目标时刻相对于窗口末尾的偏移）

    def generate_sliding_windows(self, X_data, Y_data, masks_data):
        """
        生成滑动窗口数据集。

        参数:
            X_data     : [T, H, W, C_x]，归一化后的输入特征（8 通道）
            Y_data     : [T, H, W, C_y]，归一化后的预测目标（4 通道）
            masks_data : [T, H, W]，白昼掩码

        返回:
            sliding_X     : [N, window_size, H, W, C_x]
            sliding_Y     : [N, H, W, C_y]
            sliding_masks : [N, H, W]
        """
        T, H, W, C_x = X_data.shape
        _, _, _, C_y  = Y_data.shape

        # 可生成的窗口数：滑动步长为 1，窗口不能超出序列末端
        n_windows = T - self.window_size - self.prediction_horizon + 1

        if n_windows <= 0:
            raise ValueError(
                f"数据长度不足！需要至少 {self.window_size + self.prediction_horizon} 个时间点，但只有 {T} 个")

        print(f"[滑动窗口] 原始时序长度: {T}")
        print(f"[滑动窗口] 窗口大小: {self.window_size}, 预测步长: {self.prediction_horizon}")
        print(f"[滑动窗口] 可生成窗口数量: {n_windows}")

        # 预分配输出数组（使用 float32 节省内存）
        sliding_X     = np.zeros((n_windows, self.window_size, H, W, C_x), dtype=np.float32)
        sliding_Y     = np.zeros((n_windows, H, W, C_y),                   dtype=np.float32)
        sliding_masks = np.zeros((n_windows, H, W),                         dtype=np.float32)

        print("\n[滑动窗口时间验证]")

        valid_windows    = 0    # 成功生成的窗口计数
        day_target_count = 0    # 目标时刻为白天的窗口计数（辐射预测质量分析用）

        for i in tqdm(range(n_windows), desc="生成滑动窗口"):
            start_idx  = i                         # 输入窗口起始时间步
            end_idx    = i + self.window_size       # 输入窗口结束时间步（不含）
            target_idx = i + self.window_size       # 预测目标时间步（与 end_idx 相同，因 horizon=1）

            target_mask  = masks_data[target_idx]   # 目标时刻的白昼掩码
            has_daylight = np.sum(target_mask) > 0  # 判断目标时刻是否存在白天区域

            if has_daylight:
                day_target_count += 1

                # 提取目标时刻辐射通道，用于前 5 个样本的详细验证
                target_ssrd = Y_data[target_idx, :, :, 2]   # ssrd 通道（归一化后）
                target_fdir = Y_data[target_idx, :, :, 3]   # fdir 通道（归一化后）
                day_ssrd    = target_ssrd[target_mask > 0]  # 只看白天格点
                day_fdir    = target_fdir[target_mask > 0]

                if i < 5:   # 详细打印前 5 个样本，供人工核查数据是否正确归一化
                    print(f"\n样本 {i} 验证:")
                    print(f"  目标时间索引: {target_idx}")
                    print(f"  白天像素数: {np.sum(target_mask)}/725")
                    print(f"  白天ssrd: min={day_ssrd.min():.4f}, max={day_ssrd.max():.4f}, mean={day_ssrd.mean():.4f}")
                    print(f"  白天fdir: min={day_fdir.min():.4f}, max={day_fdir.max():.4f}, mean={day_fdir.mean():.4f}")
                    print(f"  白天非零ssrd: {np.sum(day_ssrd > 0)}/{len(day_ssrd)} ({np.mean(day_ssrd > 0) * 100:.1f}%)")
                    print(f"  白天非零fdir: {np.sum(day_fdir > 0)}/{len(day_fdir)} ({np.mean(day_fdir > 0) * 100:.1f}%)")

            # 填充当前窗口的数据
            sliding_X[i]     = X_data[start_idx:end_idx]   # 历史窗口 [window_size, H, W, C_x]
            sliding_Y[i]     = Y_data[target_idx]           # 预测目标 [H, W, C_y]
            sliding_masks[i] = masks_data[target_idx]       # 目标时刻掩码 [H, W]

            valid_windows += 1

        print(f"\n[滑动窗口统计]")
        print(f"  总窗口数: {valid_windows}")
        print(f"  白天目标数: {day_target_count} ({day_target_count / valid_windows * 100:.1f}%)")

        return sliding_X, sliding_Y, sliding_masks

    def _verify_sliding_continuity(self, sliding_X, n_windows):
        """
        验证滑动窗口的时间连续性：
        相邻样本 i 和 i+1 的输入窗口应重叠 window_size-1 个时间步，
        即 sliding_X[i, 1:] 应与 sliding_X[i+1, :-1] 完全一致。
        """
        print("\n[滑动窗口验证] 检查时间连续性...")

        if n_windows > 1:
            for i in range(min(3, n_windows - 1)):
                print(f"样本 {i}: 输入时间点 [{i}~{i + self.window_size - 1}] → 预测时间点 {i + self.window_size}")
                print(f"样本 {i + 1}: 输入时间点 [{i + 1}~{i + 1 + self.window_size - 1}] → 预测时间点 {i + 1 + self.window_size}")

                # allclose 检查：重叠部分数据是否完全相同（允许浮点误差）
                overlap_check = np.allclose(sliding_X[i, 1:], sliding_X[i + 1, :-1])
                print(f"  连续性检查: {'✅ 通过' if overlap_check else '❌ 失败'}")

                if not overlap_check:
                    diff = np.mean(np.abs(sliding_X[i, 1:] - sliding_X[i + 1, :-1]))
                    print(f"  平均差异: {diff:.6f}")   # 差异过大说明窗口索引计算有误
        else:
            print("样本数量不足，跳过连续性检查")


# =================== 主程序 - 滑动窗口版本 ===================
if __name__ == "__main__":
    print("🚀 开始滑动窗口预处理...")
    print(f"窗口大小: {window_size}, 预测步长: {prediction_horizon}")

    all_main, all_aux, all_masks = [], [], []   # 逐月收集数据，最后合并

    # ── 阶段 1：逐月加载 & 处理原始数据 ──
    for month in months:
        print(f"\n======== 处理月份 {month} ========")

        # 加载三类数据：瞬时场（u10/v10）、累积场（ssrd/fdir）、时频特征
        era5_instant = xr.open_dataset(
            os.path.join(era5_base_path, month, "data_stream-oper_stepType-instant.nc")
        )
        era5_accum = xr.open_dataset(
            os.path.join(era5_base_path, month, "data_stream-oper_stepType-accum.nc")
        )
        features = xr.open_dataset(os.path.join(features_base_path, f"features_{month}.nc"))

        # 校验时间序列连续性，获取 base_time（该月第一个时刻的 UTC 时间）
        validated_time = validate_time_series(era5_instant.valid_time.values)
        base_time      = validated_time[0].replace(tzinfo=pytz.UTC)
        print(f"[主程序] 基准UTC时间: {base_time.strftime('%Y-%m-%d %H:%M:%S%z')}")

        total_hours = len(validated_time)   # 该月数据的时间步总数

        # 初始化太阳计算器（自动预计算所有时刻的白昼掩码）
        solar_calculator = SolarRadiationCalculator(
            lats=era5_instant.latitude.values,
            lons=era5_instant.longitude.values,
            base_time=base_time,
            total_hours=total_hours
        )

        # 处理 ERA5 数据：风速直读 + 辐射差分转换 + 物理约束
        main_data, solar_masks = process_era5_data(era5_instant, era5_accum, solar_calculator)

        # 数据质量验证（检查白天辐射值是否正确保留）
        validate_processed_data(main_data, solar_masks, month, solar_calculator)

        # 处理时频辅助特征
        aux_data = process_features(features, main_data.shape[0])

        # 收集各月数据到列表，等待合并
        all_main.append(main_data)
        all_aux.append(aux_data)
        all_masks.append(solar_masks)

    # ── 阶段 2：合并全年数据 ──
    main_stack = np.concatenate(all_main, axis=0)   # [T_total, H, W, 4]
    aux_stack  = np.concatenate(all_aux,  axis=0)   # [T_total, H, W, 4]
    full_mask  = np.concatenate(all_masks, axis=0)  # [T_total, H, W]

    print(f"\n[数据合并] 合并后数据形状:")
    print(f"  主特征: {main_stack.shape}")
    print(f"  辅助特征: {aux_stack.shape}")
    print(f"  掩码: {full_mask.shape}")

    # ── 阶段 3：归一化 ──
    print("\n🔧 开始归一化处理...")
    main_scaler = ImprovedRadiationScaler(rad_indices=[2, 3])   # 通道 2/3 为辐射通道
    main_scaler.fit(main_stack, full_mask)

    # Sanity check：确保 fit 后 rad_indices 未被意外清空，且辐射 std > 0
    print("[Sanity] rad_indices:", main_scaler.rad_indices)
    print("[Sanity] day_means (ssrd,fdir):", main_scaler.day_means[2:4])
    print("[Sanity] day_stds  (ssrd,fdir):", main_scaler.day_stds[2:4])

    assert list(main_scaler.rad_indices) == [2, 3], "❌ rad_indices 被意外清空！"
    assert np.all(main_scaler.day_stds[2:4] > 0),   "❌ day_stds 为 0，辐射白天数据没抓到!"

    aux_scaler = ImprovedRadiationScaler(rad_indices=[])   # 辅助特征均为非辐射通道，rad_indices 为空
    aux_scaler.fit(aux_stack, full_mask)

    # 对全量数据应用归一化变换
    print("应用归一化转换...")
    X_main_norm = main_scaler.transform(main_stack, full_mask)   # [T, H, W, 4]，辐射通道夜间为 -2.0
    X_aux_norm  = aux_scaler.transform(aux_stack,  full_mask)    # [T, H, W, 4]

    # 拼接主特征与辅助特征，共 8 通道 → 模型输入
    X_combined = np.concatenate([X_main_norm, X_aux_norm], axis=-1)  # [T, H, W, 8]
    Y_combined = X_main_norm[:, :, :, :4]   # 模型预测目标为归一化后的前 4 个物理通道

    # 验证 Y 数据的归一化是否正确（范围应在 [-2, 3] 附近，不应有原始物理量纲的大值）
    print("\n[数据验证] 检查Y数据是否已归一化...")
    for i, var in enumerate(['u10', 'v10', 'ssrd', 'fdir']):
        y_min  = Y_combined[..., i].min()
        y_max  = Y_combined[..., i].max()
        y_mean = Y_combined[..., i].mean()
        y_std  = Y_combined[..., i].std()
        print(f"  {var}: min={y_min:.4f}, max={y_max:.4f}, mean={y_mean:.4f}, std={y_std:.4f}")

    # ── 阶段 4：生成滑动窗口 ──
    print("\n🎯 开始生成滑动窗口数据...")

    window_generator = SlidingWindowGenerator(
        window_size=window_size,
        prediction_horizon=prediction_horizon
    )

    # 将连续时序切分为重叠滑动窗口样本
    sliding_X, sliding_Y, sliding_masks = window_generator.generate_sliding_windows(
        X_data=X_combined,
        Y_data=Y_combined,
        masks_data=full_mask
    )

    # ── 阶段 5：按 8:2 切分并保存 ──
    print("\n💾 开始数据分割与保存...")

    split_idx = int(0.8 * len(sliding_X))   # 前 80% 为训练集，后 20% 为测试集（按时间顺序，不打乱）

    print(f"训练集样本数: {split_idx}")
    print(f"测试集样本数: {len(sliding_X) - split_idx}")

    # 保存归一化参数（供推理/评估阶段加载 scaler 反归一化使用）
    print("保存归一化参数...")
    main_params = main_scaler.get_params().copy()
    aux_params  = aux_scaler.get_params().copy()

    # 显式写入 rad/non_rad 索引，防止加载时因 set_params 顺序问题丢失
    main_params['rad_indices']     = [2, 3]
    main_params['non_rad_indices'] = [0, 1]

    np.savez(os.path.join(output_dir, "scalers.npz"),
             main_params=main_params,
             aux_params=aux_params)

    # 保存训练集
    print("保存训练数据...")
    np.save(os.path.join(output_dir, "X_train.npy"), sliding_X[:split_idx])   # [N_train, window, H, W, 8]
    np.save(os.path.join(output_dir, "Y_train.npy"), sliding_Y[:split_idx])   # [N_train, H, W, 4]

    # 保存测试集
    print("保存测试数据...")
    np.save(os.path.join(output_dir, "X_test.npy"), sliding_X[split_idx:])    # [N_test, window, H, W, 8]
    np.save(os.path.join(output_dir, "Y_test.npy"), sliding_Y[split_idx:])    # [N_test, H, W, 4]

    # 保存全量掩码（训练集 + 测试集，供后续评估时按掩码分区计算辐射指标）
    print("保存掩码数据...")
    np.save(os.path.join(output_dir, "solar_masks.npy"), sliding_masks)        # [N_total, H, W]

    # ── 阶段 6：最终验证 ──
    print("\n🔍 最终数据验证...")

    # 重新从磁盘加载，验证保存结果与内存数据一致
    train_X      = np.load(os.path.join(output_dir, "X_train.npy"))
    train_Y      = np.load(os.path.join(output_dir, "Y_train.npy"))
    test_X       = np.load(os.path.join(output_dir, "X_test.npy"))
    test_Y       = np.load(os.path.join(output_dir, "Y_test.npy"))
    saved_masks  = np.load(os.path.join(output_dir, "solar_masks.npy"))

    print(f"✅ 训练数据: X={train_X.shape}, Y={train_Y.shape}")
    print(f"✅ 测试数据: X={test_X.shape}, Y={test_Y.shape}")
    print(f"✅ 掩码数据: {saved_masks.shape}")

    # 验证滑动窗口连续性：相邻样本的输入窗口应有 window_size-1 个重叠时间步
    if len(train_X) > 1:
        overlap_check = np.allclose(train_X[0, 1:], train_X[1, :-1])   # 样本 0 的 [1:] == 样本 1 的 [:-1]
        print(f"✅ 滑动窗口连续性: {'通过' if overlap_check else '失败'}")

    # 验证特征通道数是否符合预期（4 主特征 + 4 辅助特征 = 8）
    expected_channels = 8
    actual_channels   = train_X.shape[-1]
    print(
        f"✅ 特征通道数: {actual_channels}/{expected_channels} "
        f"{'正确' if actual_channels == expected_channels else '错误'}")

