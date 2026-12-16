import numpy as np
from numpy.fft import fft, ifft, fftshift, ifftshift, fftfreq
from scipy.signal import hilbert

def vmd(x, alpha=2000, tau=0.0, K=4, DC=0, init=1, tol=1e-7, N_iter=500):
    x = np.asarray(x, dtype=float)
    N = x.size
    t = np.arange(N)
    T = N
    x_ext = np.concatenate([x[:T][::-1], x, x[-T:][::-1]])
    N_ext = x_ext.size
    freqs = fftfreq(N_ext, d=1.0)
    w = 2*np.pi*freqs
    X = fft(x_ext)
    # 初始化
    if init == 1:
        omega = 0.5/N_ext * np.arange(K)  # 均匀
    else:
        omega = np.sort(np.abs(np.random.randn(K))) / N_ext
    if DC:
        omega[0] = 0.0
    u_hat = np.zeros((K, N_ext), dtype=complex)
    u_hat_prev = np.copy(u_hat)
    lambda_hat = np.zeros(N_ext, dtype=complex)
    for it in range(N_iter):
        u_hat_prev[:] = u_hat
        # 累计其他模态
        sum_uk = np.sum(u_hat, axis=0)
        for k in range(K):
            sum_uk -= u_hat[k, :]
            denom = 1.0 + alpha*(w - 2*np.pi*omega[k])**2
            u_hat[k, :] = (X - sum_uk + lambda_hat/2.0) / denom

            u_k_pos = u_hat[k, :].copy()
            u_k_pos[freqs < 0] = 0
            # 频率加权能量质心
            omega[k] = (np.sum(np.abs(u_k_pos)**2 * (freqs)) /
                        (np.sum(np.abs(u_k_pos)**2) + 1e-12))
            sum_uk += u_hat[k, :]
        lambda_hat += tau * (np.sum(u_hat, axis=0) - X)
        crit = np.sum([np.linalg.norm(u_hat[k,:]-u_hat_prev[k,:])**2
                       / (np.linalg.norm(u_hat_prev[k,:])**2 + 1e-12)
                       for k in range(K)])
        if crit < tol:
            break
    u = np.real(ifft(u_hat, axis=1))[:, T:T+N]
    return u, omega
def vmd_hilbert_features(x, fs, K=4, alpha=2000, tau=0.0, DC=0, init=1, tol=1e-7, N_iter=500):

    imfs, _ = vmd(x, alpha=alpha, tau=tau, K=K, DC=DC, init=init, tol=tol, N_iter=N_iter)
    N = x.size

    # Hilbert 解析信号 -> 幅值/相位/频率
    analytic = hilbert(imfs, axis=1)    # (K, N) 复值
    inst_amp = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic), axis=1)
    # 频率 = 相位一阶差分 * fs / (2*pi)
    dphi = np.diff(phase, axis=1, prepend=phase[:, :1])
    inst_freq = (dphi * fs) / (2*np.pi)

    return imfs, inst_amp, inst_freq

# ===== 示例用法 =====
if __name__ == "__main__":
    fs = 100.0
    t = np.arange(0, 5, 1/fs)
    # 叠加两个窄带分量 + 噪声
    x = 0.8*np.sin(2*np.pi*5*t) + 0.5*np.sin(2*np.pi*15*t + 0.3) + 0.2*np.random.randn(t.size)

    imfs, amp, freq = vmd_hilbert_features(x, fs, K=3, alpha=2000)
    # 对每个模态 k，amp[k] 即瞬时幅值，freq[k] 即瞬时频率
