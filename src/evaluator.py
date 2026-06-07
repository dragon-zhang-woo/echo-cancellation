"""效果评估与可视化 —— 成员B、D 负责"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


class Evaluator:
    """客观评价指标计算"""

    @staticmethod
    def mse(original: np.ndarray, processed: np.ndarray) -> float:
        """均方误差 (Mean Squared Error)"""
        original, processed = Evaluator._validate_pair(original, processed)
        return float(np.mean((original - processed) ** 2))

    @staticmethod
    def snr(signal: np.ndarray, noise: np.ndarray) -> float:
        """信噪比 (dB)"""
        signal, noise = Evaluator._validate_pair(signal, noise)
        power_signal = float(np.mean(signal ** 2))
        power_noise = float(np.mean(noise ** 2))
        if power_noise == 0:
            return float("inf")
        if power_signal == 0:
            return float("-inf")
        return float(10 * np.log10(power_signal / power_noise))

    @staticmethod
    def snr_improvement(original: np.ndarray, echo: np.ndarray,
                        cleaned: np.ndarray) -> float:
        """信噪比改善量 (dB)

        SNR_before = SNR(original, echo - original)
        SNR_after  = SNR(original, cleaned - original)
        improvement = SNR_after - SNR_before
        """
        original, echo = Evaluator._validate_pair(original, echo)
        _, cleaned = Evaluator._validate_pair(original, cleaned)
        noise_before = echo - original
        noise_after = cleaned - original
        snr_before = Evaluator.snr(original, noise_before)
        snr_after = Evaluator.snr(original, noise_after)
        return float(snr_after - snr_before)

    @staticmethod
    def _validate_pair(a: np.ndarray,
                       b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError("输入数组形状必须一致")
        if a.size == 0:
            raise ValueError("输入数组不能为空")
        return a, b


class Visualizer:
    """时域/频域可视化"""

    @staticmethod
    def plot_waveform(signal: np.ndarray, sr: int,
                      title: str = "Waveform", ax=None) -> None:
        """绘制时域波形"""
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        t = np.arange(len(signal)) / sr
        ax.plot(t, signal, linewidth=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    @staticmethod
    def plot_spectrum(signal: np.ndarray, sr: int,
                      title: str = "Spectrum", ax=None) -> None:
        """绘制幅度谱"""
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))
        n_samples = len(signal)
        freq = np.fft.rfftfreq(n_samples, 1 / sr)
        spectrum = np.abs(np.fft.rfft(signal))
        ax.plot(freq, 20 * np.log10(spectrum + 1e-10), linewidth=0.5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    @staticmethod
    def plot_comparison(original: np.ndarray, echo: np.ndarray,
                        cleaned: np.ndarray, sr: int,
                        title: str = "Comparison",
                        save_path: str | None = None,
                        show: bool = True) -> None:
        """三信号时域 + 频谱对比图"""
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        fig.suptitle(title, fontsize=14)

        labels = ["Original", "With Echo", "Cleaned"]
        signals = [original, echo, cleaned]

        for i, (label, sig) in enumerate(zip(labels, signals)):
            Visualizer.plot_waveform(sig, sr, title=label,
                                     ax=axes[i, 0])
            Visualizer.plot_spectrum(sig, sr, title=f"{label} Spectrum",
                                     ax=axes[i, 1])

        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)

    @staticmethod
    def plot_error_curve(error_curve: np.ndarray, sr: int,
                         title: str = "Error Convergence",
                         save_path: str | None = None,
                         show: bool = True) -> None:
        """绘制自适应滤波误差收敛曲线"""
        fig = plt.figure(figsize=(10, 4))
        t = np.arange(len(error_curve)) / sr
        plt.plot(t, 10 * np.log10(error_curve + 1e-10), linewidth=0.5)
        plt.xlabel("Time (s)")
        plt.ylabel("Squared Error (dB)")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)
