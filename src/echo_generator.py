"""回波产生器 —— 成员C 负责"""

import numpy as np


class EchoGenerator:
    """回波产生器：单重回波、多重回波、混响"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def add_single_echo(self, signal: np.ndarray, alpha: float,
                        delay_sec: float) -> np.ndarray:
        """添加单重回波: y[n] = x[n] + alpha * x[n-D]"""
        signal = self._validate_signal(signal)
        delay_samples = self._delay_to_samples(delay_sec, len(signal))
        if not np.isfinite(alpha):
            raise ValueError("alpha 必须为有限数")

        echo = np.zeros_like(signal)
        echo[delay_samples:] = signal[:-delay_samples]
        result = signal + alpha * echo
        return result.astype(np.float32)

    def add_multi_echo(self, signal: np.ndarray,
                       params: list[tuple[float, float]]) -> np.ndarray:
        """添加多重回波。

        Args:
            signal: 原始语音信号
            params: [(alpha1, delay_sec1), (alpha2, delay_sec2), ...]
        Returns:
            带回波的语音信号
        """
        signal = self._validate_signal(signal)
        result = signal.copy()
        for alpha, delay_sec in params:
            if not np.isfinite(alpha):
                raise ValueError("alpha 必须为有限数")
            delay_samples = self._delay_to_samples(delay_sec, len(signal))
            echo = np.zeros_like(signal)
            echo[delay_samples:] = signal[:-delay_samples]
            result += alpha * echo
        return result.astype(np.float32)

    def add_reverberation(self, signal: np.ndarray,
                          rt60: float = 0.5) -> np.ndarray:
        """添加简单混响效果（Schroeder 混响器的简化版）。

        y[n] = x[n] + sum_{k=1}^K g^k * x[n - k*D0]
        """
        signal = self._validate_signal(signal)
        if not np.isfinite(rt60) or rt60 <= 0:
            raise ValueError("rt60 必须为正的有限数")

        delay_base = max(1, int(0.05 * self.sr))
        num_echoes = int(rt60 / 0.05)
        gain = 10 ** (-3 * 0.05 / rt60)
        result = signal.copy()
        for k in range(1, num_echoes + 1):
            delay_samples = k * delay_base
            if delay_samples >= len(signal):
                break
            echo = np.zeros_like(signal)
            echo[delay_samples:] = signal[:-delay_samples]
            result += (gain ** k) * echo
        return result.astype(np.float32)

    @staticmethod
    def _validate_signal(signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 1:
            raise ValueError("音频信号必须是一维数组")
        if len(signal) == 0:
            raise ValueError("音频信号不能为空")
        return signal

    def _delay_to_samples(self, delay_sec: float, signal_length: int) -> int:
        if not np.isfinite(delay_sec) or delay_sec <= 0:
            raise ValueError("delay_sec 必须为正的有限数")
        delay_samples = int(delay_sec * self.sr)
        if delay_samples <= 0:
            raise ValueError("delay_sec 对当前采样率过小")
        if delay_samples >= signal_length:
            raise ValueError("延迟时间过长，不能超过信号时长")
        return delay_samples
