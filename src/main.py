"""主程序入口 —— 成员A 负责"""

import sys
import os
from pathlib import Path

import numpy as np

# 添加 src 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audio_io import AudioIO
from echo_generator import EchoGenerator
from echo_canceller import EchoCanceller
from adaptive_filter import EchoCancellerAdaptive
from evaluator import Evaluator, Visualizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECORDING_PATH = PROJECT_ROOT / "data" / "recordings" / "test.wav"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
SR = 16000


def _speech_like_signal(sr: int, duration_sec: float = 3.0) -> np.ndarray:
    """生成稳定可复现实验信号，兼顾语音包络和参数估计可靠性。"""
    rng = np.random.RandomState(2025)
    t = np.arange(0, duration_sec, 1 / sr)
    carrier = (0.28 * np.sin(2 * np.pi * 180 * t) +
               0.18 * np.sin(2 * np.pi * 360 * t) +
               0.10 * np.sin(2 * np.pi * 720 * t))
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 2.2 * t) ** 2
    noise = 0.035 * rng.randn(len(t))
    signal = envelope * carrier + noise
    return signal.astype(np.float32)


def _noise_like_signal(sr: int, duration_sec: float = 3.0) -> np.ndarray:
    """生成适合自相关延迟估计和自适应滤波验证的噪声型信号。"""
    rng = np.random.RandomState(42)
    return (rng.randn(int(sr * duration_sec)) * 0.1).astype(np.float32)


def _load_or_generate(audio: AudioIO, sr: int,
                      fallback: str = "speech") -> np.ndarray:
    """优先加载真实录音；不存在时使用合成信号保证脚本可运行。"""
    if RECORDING_PATH.exists():
        original, loaded_sr = audio.load(str(RECORDING_PATH))
        if loaded_sr != sr:
            print(f"录音采样率为 {loaded_sr} Hz，本次实验默认使用 {sr} Hz")
        if original.ndim > 1:
            original = original.mean(axis=1)
        return AudioIO.normalize(original).astype(np.float32)

    print("未找到录音文件，使用合成的测试信号")
    if fallback == "noise":
        return _noise_like_signal(sr)
    return AudioIO.normalize(_speech_like_signal(sr)).astype(np.float32)


def demo_known_params():
    """演示：已知参数的逆滤波消除回波"""
    print("=" * 50)
    print("场景 1: 已知参数逆滤波消除")
    print("=" * 50)

    sr = SR
    audio = AudioIO(sr)
    generator = EchoGenerator(sr)
    canceller = EchoCanceller(sr)
    evaluator = Evaluator()
    visualizer = Visualizer()

    # 1. 录制或加载语音
    original = _load_or_generate(audio, sr)

    # 2. 添加回波
    alpha, delay_sec = 0.5, 0.3
    echo_signal = generator.add_single_echo(original, alpha, delay_sec)

    # 3. 逆滤波消除
    D = int(delay_sec * sr)
    cleaned = canceller.inverse_filter(echo_signal, alpha, D)

    # 4. 评估
    mse_val = evaluator.mse(original, cleaned)
    imp = evaluator.snr_improvement(original, echo_signal, cleaned)
    print(f"MSE (original vs cleaned): {mse_val:.6f}")
    print(f"SNR improvement: {imp:.2f} dB")

    # 5. 保存音频和可视化
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audio.save(original, str(RESULTS_DIR / "known_original.wav"))
    audio.save(echo_signal, str(RESULTS_DIR / "known_echo.wav"))
    audio.save(cleaned, str(RESULTS_DIR / "known_cleaned.wav"))
    visualizer.plot_comparison(original, echo_signal, cleaned, sr,
                               title=f"Known-Parameter Cancellation "
                                     f"(alpha={alpha}, delay={delay_sec}s)",
                               save_path=str(RESULTS_DIR /
                                             "known_comparison.png"),
                               show=False)


def demo_unknown_params():
    """演示：参数未知时的自适应回波消除"""
    print("=" * 50)
    print("场景 2: 自适应 LMS/NLMS 回波消除（参数未知）")
    print("=" * 50)

    sr = SR
    audio = AudioIO(sr)
    generator = EchoGenerator(sr)
    canceller = EchoCancellerAdaptive(sr)
    evaluator = Evaluator()
    visualizer = Visualizer()

    # 使用噪声型测试信号，避免纯音或强周期信号造成自相关峰歧义
    original = _load_or_generate(audio, sr, fallback="noise")

    # 添加回波（参数对消除器"未知"）
    alpha, delay_sec = 0.5, 0.3
    echo_signal = generator.add_single_echo(original, alpha, delay_sec)

    # 估计延迟
    D_est = EchoCancellerAdaptive.estimate_delay_autocorr(echo_signal, sr)
    print(f"真实延迟: {int(delay_sec * sr)} samples, "
          f"估计延迟: {D_est} samples")

    # NLMS 自适应消除。自相关估计可能受语音周期影响而偏小，
    # 因此演示中使用覆盖 0.35s 以内回波的保守阶数。
    filter_order = max(D_est + 64, int(0.35 * sr))
    print(f"自适应滤波器阶数: {filter_order}")
    cleaned, error_curve = canceller.cancel(
        original, echo_signal, filter_order=filter_order,
        mu=0.5, algorithm="nlms"
    )

    # 跳过滤波器权重尚未充分收敛的暂态区间
    valid_start = min(max(filter_order, len(original) * 3 // 4),
                      len(original) - 1)
    mse_val = evaluator.mse(original[valid_start:], cleaned[valid_start:])
    imp = evaluator.snr_improvement(original[valid_start:],
                                    echo_signal[valid_start:],
                                    cleaned[valid_start:])
    print(f"MSE (稳态): {mse_val:.6f}")
    print(f"SNR improvement (稳态): {imp:.2f} dB")

    # 保存音频和可视化
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audio.save(original, str(RESULTS_DIR / "adaptive_original.wav"))
    audio.save(echo_signal, str(RESULTS_DIR / "adaptive_echo.wav"))
    audio.save(cleaned, str(RESULTS_DIR / "adaptive_cleaned.wav"))
    visualizer.plot_comparison(original, echo_signal, cleaned, sr,
                               title="Adaptive NLMS Cancellation",
                               save_path=str(RESULTS_DIR /
                                             "adaptive_comparison.png"),
                               show=False)
    visualizer.plot_error_curve(error_curve, sr,
                                title="NLMS Error Convergence",
                                save_path=str(RESULTS_DIR /
                                              "adaptive_error_curve.png"),
                                show=False)

    print(f"结果已保存到: {RESULTS_DIR}")


if __name__ == "__main__":
    demo_known_params()
    demo_unknown_params()
