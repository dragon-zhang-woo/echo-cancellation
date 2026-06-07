"""回波消除器（已知参数逆滤波 + 参数估计）—— 成员C 负责"""

import numpy as np


class EchoCanceller:
    """已知参数的回波消除器（逆滤波器）"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def inverse_filter(self, echo_signal: np.ndarray, alpha: float,
                       delay_samples: int) -> np.ndarray:
        """已知参数的 IIR 逆滤波器。

        单回波系统为 y[n] = x[n] + alpha*x[n-D]，其精确逆滤波递推为：
        x_hat[n] = y[n] - alpha*x_hat[n-D]。注意递推项使用的是前面
        已经恢复出的 cleaned sample，而不是 y[n-D]。

        注：此为 IIR 滤波器，仅当 |alpha| < 1 时稳定。
        """
        echo_signal = self._validate_signal(echo_signal)
        delay_samples = self._validate_delay(delay_samples, len(echo_signal))
        if not np.isfinite(alpha):
            raise ValueError("alpha 必须为有限数")
        if abs(alpha) >= 1:
            raise ValueError("IIR 逆滤波要求 |alpha| < 1")

        cleaned = echo_signal.copy()
        for n in range(delay_samples, len(cleaned)):
            cleaned[n] = echo_signal[n] - alpha * cleaned[n - delay_samples]
        return cleaned.astype(np.float32)

    def inverse_filter_fir(self, echo_signal: np.ndarray, alpha: float,
                           delay_samples: int,
                           num_terms: int = 20) -> np.ndarray:
        """FIR 近似逆滤波器（避免 IIR 递归稳定性问题）。

        x_hat[n] = y[n] - alpha*y[n-D] + alpha^2*y[n-2D] - ...
        """
        echo_signal = self._validate_signal(echo_signal)
        delay_samples = self._validate_delay(delay_samples, len(echo_signal))
        if not np.isfinite(alpha):
            raise ValueError("alpha 必须为有限数")
        if num_terms <= 0:
            raise ValueError("num_terms 必须为正整数")

        cleaned = echo_signal.copy()
        for k in range(1, int(num_terms)):
            coeff = (-alpha) ** k
            d = k * delay_samples
            if d >= len(echo_signal):
                break
            shifted = np.zeros_like(echo_signal)
            shifted[d:] = echo_signal[:-d]
            cleaned += coeff * shifted
        return cleaned.astype(np.float32)

    def estimate_alpha(self, echo_signal: np.ndarray,
                       delay_samples: int) -> float:
        """已知延迟 D，通过归一化相关估计单回波衰减系数 alpha。

        对白噪声/语音类参考信号，单回波模型满足
        rho = R_yy[D] / R_yy[0] ≈ alpha / (1 + alpha^2)。
        因此由二次关系反解 |alpha| < 1 的稳定解。
        """
        echo_signal = self._validate_signal(echo_signal)
        delay_samples = self._validate_delay(delay_samples, len(echo_signal))
        y = echo_signal - np.mean(echo_signal)
        head = y[:-delay_samples]
        tail = y[delay_samples:]
        denom = float(np.sqrt(np.dot(head, head) * np.dot(tail, tail)))
        if denom == 0:
            return 0.0

        rho = float(np.dot(tail, head) / denom)
        if rho == 0:
            return 0.0

        sign = 1.0 if rho > 0 else -1.0
        magnitude = min(abs(rho), 0.499999)
        alpha_abs = ((1 - np.sqrt(1 - 4 * magnitude * magnitude)) /
                     (2 * magnitude))
        return float(sign * alpha_abs)

    def estimate_delay_cepstrum(self, echo_signal: np.ndarray) -> int:
        """通过倒谱分析估计延迟 D"""
        echo_signal = self._validate_signal(echo_signal)
        spectrum = np.fft.fft(echo_signal, n=2 * len(echo_signal))
        log_spectrum = np.log(np.abs(spectrum) + 1e-10)
        cepstrum = np.real(np.fft.ifft(log_spectrum))
        search_start = int(0.005 * self.sr)
        search_end = len(cepstrum) // 2
        if search_start >= search_end:
            raise ValueError("信号过短，无法进行倒谱延迟估计")
        peak_idx = np.argmax(np.abs(cepstrum[search_start:search_end]))
        return search_start + peak_idx

    def estimate_delay_autocorr(self, echo_signal: np.ndarray,
                                min_delay_sec: float = 0.01,
                                max_delay_sec: float = 2.0) -> int:
        """通过去均值、归一化自相关法估计回波延迟 D。"""
        echo_signal = self._validate_signal(echo_signal)
        if min_delay_sec <= 0 or max_delay_sec <= 0:
            raise ValueError("搜索延迟范围必须为正")
        if min_delay_sec >= max_delay_sec:
            raise ValueError("min_delay_sec 必须小于 max_delay_sec")

        y = echo_signal - np.mean(echo_signal)
        energy = y * y
        if float(np.sum(energy)) == 0:
            raise ValueError("信号能量为零，无法估计延迟")

        start = max(1, int(min_delay_sec * self.sr))
        end = min(int(max_delay_sec * self.sr), len(y) - 1)
        if start >= end:
            raise ValueError("信号过短或搜索范围无效，无法估计延迟")

        autocorr = np.correlate(y, y, mode="full")[len(y) - 1:]
        prefix_energy = np.concatenate(([0.0], np.cumsum(energy)))
        lags = np.arange(start, end)
        head_energy = prefix_energy[len(y) - lags]
        tail_energy = prefix_energy[len(y)] - prefix_energy[lags]
        denom = np.sqrt(head_energy * tail_energy)
        valid = denom > 0
        if not np.any(valid):
            raise ValueError("搜索范围内信号能量不足，无法估计延迟")

        scores = np.zeros_like(lags, dtype=np.float64)
        scores[valid] = np.abs(autocorr[lags][valid] / denom[valid])
        return int(lags[int(np.argmax(scores))])

    def estimate_parameters(self, echo_signal: np.ndarray
                            ) -> tuple[float, int]:
        """综合估计回波参数 (alpha, delay_samples)"""
        delay_samples = self.estimate_delay_autocorr(echo_signal)
        alpha = self.estimate_alpha(echo_signal, delay_samples)
        return alpha, delay_samples

    @staticmethod
    def _validate_signal(signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 1:
            raise ValueError("音频信号必须是一维数组")
        if len(signal) == 0:
            raise ValueError("音频信号不能为空")
        return signal

    @staticmethod
    def _validate_delay(delay_samples: int, signal_length: int) -> int:
        delay_samples = int(delay_samples)
        if delay_samples <= 0:
            raise ValueError("delay_samples 必须为正整数")
        if delay_samples >= signal_length:
            raise ValueError("delay_samples 必须小于信号长度")
        return delay_samples
