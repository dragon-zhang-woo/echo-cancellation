"""LMS / NLMS 自适应滤波器核心 —— 成员D 负责"""

import numpy as np


class AdaptiveFilter:
    """LMS / NLMS 自适应滤波器"""

    def __init__(self, filter_order: int, mu: float):
        """
        Args:
            filter_order: FIR 滤波器阶数
            mu: 收敛步长
        """
        self.order = filter_order
        self.mu = mu
        self.weights = np.zeros(filter_order)

    def reset(self) -> None:
        """重置滤波器权重"""
        self.weights = np.zeros(self.order)

    def lms(self, reference: np.ndarray,
            desired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """LMS 自适应滤波

        w[n+1] = w[n] + mu * e[n] * x[n]
        e[n] = d[n] - w^T[n] * x[n]

        Args:
            reference: 参考信号 x[n]（原始语音）
            desired: 期望信号 d[n]（带回波的语音）
        Returns:
            (output, error_curve): 输出信号和误差收敛曲线
        """
        N = len(reference)
        self.reset()
        output = np.zeros(N, dtype=np.float32)
        error_curve = np.zeros(N, dtype=np.float32)

        for n in range(self.order, N):
            x = reference[n:n - self.order:-1]  # 当前输入向量
            y = np.dot(self.weights, x)
            e = desired[n] - y
            self.weights += self.mu * e * x
            output[n] = e
            error_curve[n] = e * e

        return output, error_curve

    def nlms(self, reference: np.ndarray, desired: np.ndarray,
             eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """归一化 LMS (NLMS) 自适应滤波

        w[n+1] = w[n] + (mu / (eps + ||x[n]||^2)) * e[n] * x[n]

        Args:
            reference: 参考信号 x[n]（原始语音）
            desired: 期望信号 d[n]（带回波的语音）
            eps: 正则化项，防止除零
        Returns:
            (output, error_curve): 输出信号和误差收敛曲线
        """
        N = len(reference)
        self.reset()
        output = np.zeros(N, dtype=np.float32)
        error_curve = np.zeros(N, dtype=np.float32)

        for n in range(self.order, N):
            x = reference[n:n - self.order:-1]
            y = np.dot(self.weights, x)
            e = desired[n] - y
            norm = eps + np.dot(x, x)
            self.weights += (self.mu / norm) * e * x
            output[n] = e
            error_curve[n] = e * e

        return output, error_curve


class EchoCancellerAdaptive:
    """自适应回波消除器（参数未知时使用）"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def cancel(self, reference: np.ndarray, echo_signal: np.ndarray,
               filter_order: int = 256, mu: float = 0.1,
               algorithm: str = "nlms") -> tuple[np.ndarray, np.ndarray]:
        """自适应回波消除

        Args:
            reference: 参考信号（原始语音）
            echo_signal: 带回波的语音信号
            filter_order: 自适应滤波器阶数
            mu: 收敛步长
            algorithm: "lms" 或 "nlms"
        Returns:
            (cleaned_signal, error_curve)
        """
        af = AdaptiveFilter(filter_order, mu)
        if algorithm == "nlms":
            return af.nlms(reference, echo_signal)
        else:
            return af.lms(reference, echo_signal)

    @staticmethod
    def estimate_delay_autocorr(signal: np.ndarray, sr: int,
                                min_delay_ms: float = 10.0,
                                max_delay_sec: float = 2.0) -> int:
        """通过自相关法估计回波延迟 D

        Args:
            signal: 带回波的信号
            sr: 采样率
            min_delay_ms: 最小搜索延迟（毫秒）
            max_delay_sec: 最大搜索延迟（秒）
        Returns:
            估计的延迟采样点数
        """
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[len(autocorr) // 2:]
        start = int(min_delay_ms / 1000 * sr)
        end = min(int(max_delay_sec * sr), len(autocorr))
        peak_idx = np.argmax(autocorr[start:end])
        return start + peak_idx
