"""回波产生器 —— 成员C 负责"""

import numpy as np


class EchoGenerator:
    """回波产生器：单重回波、多重回波、混响"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def add_single_echo(self, signal: np.ndarray, alpha: float,
                        delay_sec: float) -> np.ndarray:
        """添加单重回波: y[n] = x[n] + alpha * x[n-D]

        Args:
            signal: 原始语音信号
            alpha: 衰减系数 (0 < alpha < 1)
            delay_sec: 延迟时间（秒）
        Returns:
            带回波的语音信号
        """
        D = int(delay_sec * self.sr)
        if D >= len(signal):
            raise ValueError("延迟时间过长，不能超过信号时长")
        echo = np.zeros_like(signal)
        echo[D:] = signal[:-D]
        return signal + alpha * echo

    def add_multi_echo(self, signal: np.ndarray,
                       params: list[tuple[float, float]]) -> np.ndarray:
        """添加多重回波

        Args:
            signal: 原始语音信号
            params: [(alpha1, delay_sec1), (alpha2, delay_sec2), ...]
        Returns:
            带回波的语音信号
        """
        result = signal.copy().astype(np.float64)
        for alpha, delay_sec in params:
            D = int(delay_sec * self.sr)
            if D >= len(signal):
                raise ValueError(f"延迟时间 {delay_sec}s 过长")
            echo = np.zeros_like(signal)
            echo[D:] = signal[:-D]
            result += alpha * echo
        return result.astype(np.float32)

    def add_reverberation(self, signal: np.ndarray,
                          rt60: float = 0.5) -> np.ndarray:
        """添加简单混响效果（Schroeder 混响器的简化版）
        y[n] = x[n] + sum_{k=1}^K g^k * x[n - k*D0]

        Args:
            signal: 原始语音信号
            rt60: 混响时间（秒）
        Returns:
            加混响后的语音信号
        """
        D0 = int(0.05 * self.sr)  # 50ms 基础延迟
        num_echoes = int(rt60 / 0.05)
        g = 10 ** (-3 * 0.05 / rt60)  # 使 RT60 时间后衰减 60dB
        result = signal.copy().astype(np.float64)
        for k in range(1, num_echoes + 1):
            d = k * D0
            if d >= len(signal):
                break
            echo = np.zeros_like(signal)
            echo[d:] = signal[:-d]
            result += (g ** k) * echo
        return result.astype(np.float32)
