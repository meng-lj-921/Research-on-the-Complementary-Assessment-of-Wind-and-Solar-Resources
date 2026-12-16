from sklearn.preprocessing import StandardScaler
import numpy as np

def fuse_features_flat_rough_sun(Fflat, Frough, Fsun, E, w_flat=0.25, w_rough=0.25, w_sun=0.25, w_E=0.25):
    """
    将平坦区(S-Transform)、非平坦区(VMD-Hilbert)、辐射先验与风光要素向量 E(t) 融合
    输入:
        Fflat: (T, Df)  平坦区时频特征 (如: [ridge_freq, ridge_energy, ...])
        Frough:(T, Dr)  非平坦区时频特征 (如: 各 IMF 的瞬时幅值/频率统计等)
        Fsun : (T, Ds)  辐射几何先验 (太阳高度角/方位角/天顶角校正等)
        E    : (T, De)  ERA5 风光要素 (U10,V10,SSRD,FDIR)
    返回:
        F    : (T, Df+Dr+Ds+De) 融合特征
    """
    scaler = StandardScaler()
    Fflat_ = scaler.fit_transform(Fflat)
    Frough_ = scaler.fit_transform(Frough)
    Fsun_ = scaler.fit_transform(Fsun)
    E_ = scaler.fit_transform(E)

    F = w_flat*Fflat_ + w_rough*Frough_ + w_sun*Fsun_ + w_E*E_
    return np.hstack([Fflat_, Frough_, Fsun_, E_]), F  # 返回标准化拼接与加权融合两种形态
