"""LMS / NLMS 自适应滤波器核心 —— 成员D 负责"""

import numpy as np


class AdaptiveFilter:
    """LMS / NLMS 自适应 FIR 滤波器"""

    def __init__(self, filter_order: int, mu: float):
        """
        Args:
            filter_order: FIR 滤波器阶数，必须小于待处理信号长度
            mu: 收敛步长，必须为正数
        """
        if filter_order <= 0:
            raise ValueError("filter_order 必须为正整数")
        if not np.isfinite(mu) or mu <= 0:
            raise ValueError("mu 必须为正的有限数")

        self.order = int(filter_order)
        self.mu = float(mu)
        self.weights = np.zeros(self.order, dtype=np.float64)

    def reset(self) -> None:
        """重置滤波器权重"""
        self.weights = np.zeros(self.order, dtype=np.float64)

    def adapt(self, reference: np.ndarray, desired: np.ndarray,
              algorithm: str = "nlms", eps: float = 1e-6
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """用 LMS/NLMS 估计 desired 中可由 reference 解释的分量。

        对每个样本构造输入向量 x[n]，估计 y[n] = w^T[n]x[n]，
        残差 e[n] = d[n] - y[n] 用于更新权重。该接口用于系统辨识：
        estimated 是被学习到的路径输出，residual 是未解释的剩余分量。

        Args:
            reference: 参考输入 x[n]
            desired: 待学习目标 d[n]
            algorithm: "lms" 或 "nlms"
            eps: NLMS 正则化项，防止除零
        Returns:
            (estimated, residual, error_curve)
        """
        reference, desired = self._validate_signals(reference, desired)
        algorithm = algorithm.lower()
        if algorithm not in {"lms", "nlms"}:
            raise ValueError("algorithm 必须为 'lms' 或 'nlms'")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps 必须为正的有限数")

        n_samples = len(reference)
        self.reset()
        estimated = np.zeros(n_samples, dtype=np.float64)
        residual = desired.copy()
        error_curve = np.zeros(n_samples, dtype=np.float64)

        for n in range(self.order, n_samples):
            x_vec = reference[n:n - self.order:-1]
            y = float(np.dot(self.weights, x_vec))
            error = desired[n] - y

            if algorithm == "nlms":
                scale = self.mu / (eps + float(np.dot(x_vec, x_vec)))
            else:
                scale = self.mu
            self.weights += scale * error * x_vec

            estimated[n] = y
            residual[n] = error
            error_curve[n] = error * error

        return (estimated.astype(np.float32),
                residual.astype(np.float32),
                error_curve.astype(np.float32))

    def lms(self, reference: np.ndarray,
            desired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """LMS 自适应滤波，返回目标信号残差和误差曲线。"""
        _, residual, error_curve = self.adapt(reference, desired,
                                             algorithm="lms")
        return residual, error_curve

    def nlms(self, reference: np.ndarray, desired: np.ndarray,
             eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """归一化 LMS (NLMS)，返回目标信号残差和误差曲线。"""
        _, residual, error_curve = self.adapt(reference, desired,
                                             algorithm="nlms", eps=eps)
        return residual, error_curve

    def _validate_signals(self, reference: np.ndarray,
                          desired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        reference = np.asarray(reference, dtype=np.float64)
        desired = np.asarray(desired, dtype=np.float64)
        if reference.ndim != 1 or desired.ndim != 1:
            raise ValueError("reference 和 desired 必须是一维信号")
        if len(reference) != len(desired):
            raise ValueError("reference 和 desired 长度必须一致")
        if len(reference) == 0:
            raise ValueError("输入信号不能为空")
        if self.order >= len(reference):
            raise ValueError("filter_order 必须小于信号长度")
        return reference, desired


class EchoCancellerAdaptive:
    """自适应回波消除器（参数未知时使用）"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def cancel(self, reference: np.ndarray, echo_signal: np.ndarray,
               filter_order: int = 256, mu: float = 0.1,
               algorithm: str = "nlms") -> tuple[np.ndarray, np.ndarray]:
        """自适应回波消除。

        本实验中 reference 是原始干净语音，echo_signal 是带回波语音。
        自适应滤波器学习回波分量 echo_signal - reference，再从
        echo_signal 中扣除估计回波，得到 cleaned_signal。

        Args:
            reference: 参考信号（原始语音）
            echo_signal: 带回波的语音信号
            filter_order: 自适应滤波器阶数
            mu: 收敛步长
            algorithm: "lms" 或 "nlms"
        Returns:
            (cleaned_signal, error_curve)
        """
        reference = np.asarray(reference, dtype=np.float64)
        echo_signal = np.asarray(echo_signal, dtype=np.float64)
        if reference.ndim != 1 or echo_signal.ndim != 1:
            raise ValueError("reference 和 echo_signal 必须是一维信号")
        if len(reference) != len(echo_signal):
            raise ValueError("reference 和 echo_signal 长度必须一致")
        if len(reference) == 0:
            raise ValueError("输入信号不能为空")

        desired_echo = echo_signal - reference
        adaptive_filter = AdaptiveFilter(filter_order, mu)
        estimated_echo, _, error_curve = adaptive_filter.adapt(
            reference,
            desired_echo,
            algorithm=algorithm,
        )
        cleaned = echo_signal - estimated_echo.astype(np.float64)
        return cleaned.astype(np.float32), error_curve

    @staticmethod
    def estimate_delay_autocorr(signal: np.ndarray, sr: int,
                                min_delay_ms: float = 10.0,
                                max_delay_sec: float = 2.0) -> int:
        """通过归一化自相关法估计回波延迟 D。"""
        try:
            from echo_canceller import EchoCanceller
        except ImportError:
            from .echo_canceller import EchoCanceller

        return EchoCanceller(sr).estimate_delay_autocorr(
            signal,
            min_delay_sec=min_delay_ms / 1000,
            max_delay_sec=max_delay_sec,
        )
