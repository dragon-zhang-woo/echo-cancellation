"""回波消除器（已知参数逆滤波 + 参数估计）—— 成员C 负责"""

import numpy as np


class EchoCanceller:
    """已知参数的回波消除器（逆滤波器）"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def inverse_filter(self, echo_signal: np.ndarray, alpha: float,
                       delay_samples: int) -> np.ndarray:
        """已知参数的逆滤波器: x_hat[n] = y[n] - alpha * y[n-D]

        注：此为 IIR 滤波器，当 |alpha| < 1 时稳定。

        Args:
            echo_signal: 带回波的信号
            alpha: 衰减系数
            delay_samples: 延迟采样点数
        Returns:
            消除回波后的信号
        """
        cleaned = echo_signal.copy().astype(np.float64)
        for n in range(delay_samples, len(cleaned)):
            cleaned[n] = echo_signal[n] - alpha * cleaned[n - delay_samples]
        return cleaned.astype(np.float32)

    def inverse_filter_fir(self, echo_signal: np.ndarray, alpha: float,
                           delay_samples: int) -> np.ndarray:
        """FIR 近似逆滤波器（避免 IIR 稳定性问题）
        x_hat[n] = y[n] - alpha*y[n-D] + alpha^2*y[n-2D] - alpha^3*y[n-3D] + ...

        Args:
            echo_signal: 带回波的信号
            alpha: 衰减系数
            delay_samples: 延迟采样点数
        Returns:
            消除回波后的信号
        """
        cleaned = echo_signal.copy().astype(np.float64)
        sign = -1.0
        power = 1.0
        residual = echo_signal.copy().astype(np.float64)
        for k in range(1, 20):  # FIR 截断
            power *= alpha
            sign *= -1.0
            d = k * delay_samples
            if d >= len(echo_signal):
                break
            shifted = np.zeros_like(echo_signal)
            shifted[d:] = echo_signal[:-d]
            residual = sign * power * shifted
            cleaned += residual
        return cleaned.astype(np.float32)

    def estimate_alpha(self, echo_signal: np.ndarray,
                       delay_samples: int) -> float:
        """已知延迟 D，通过自相关估计衰减系数 alpha

        alpha ≈ R_{yy}[D] / R_{yy}[0]
        """
        R0 = np.dot(echo_signal, echo_signal)
        R_D = np.dot(echo_signal[delay_samples:], echo_signal[:-delay_samples])
        return R_D / R0 if R0 > 0 else 0.0

    def estimate_delay_cepstrum(self, echo_signal: np.ndarray) -> int:
        """通过倒谱分析估计延迟 D"""
        spectrum = np.fft.fft(echo_signal, n=2 * len(echo_signal))
        log_spectrum = np.log(np.abs(spectrum) + 1e-10)
        cepstrum = np.real(np.fft.ifft(log_spectrum))
        # 在倒谱域搜索峰值（排除 0 点附近）
        search_start = int(0.005 * self.sr)  # 排除 5ms 以内的伪峰
        search_end = len(cepstrum) // 2
        peak_idx = np.argmax(np.abs(cepstrum[search_start:search_end]))
        return search_start + peak_idx

    def estimate_delay_autocorr(self, echo_signal: np.ndarray) -> int:
        """通过自相关法估计延迟 D"""
        autocorr = np.correlate(echo_signal, echo_signal, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]  # 只取正半轴
        # 搜索自相关函数的第二个显著峰值
        search_start = int(0.01 * self.sr)  # 排除 10ms 以内
        search_end = min(int(2.0 * self.sr), len(autocorr))  # 最多搜索 2 秒
        peak_idx = np.argmax(autocorr[search_start:search_end])
        return search_start + peak_idx

    def estimate_parameters(self, echo_signal: np.ndarray
                            ) -> tuple[float, int]:
        """综合估计回波参数 (alpha, delay_samples)"""
        D = self.estimate_delay_autocorr(echo_signal)
        alpha = self.estimate_alpha(echo_signal, D)
        return alpha, D
