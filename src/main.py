"""主程序入口 —— 成员A 负责"""

import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audio_io import AudioIO
from echo_generator import EchoGenerator
from echo_canceller import EchoCanceller
from adaptive_filter import EchoCancellerAdaptive
from evaluator import Evaluator, Visualizer


def demo_known_params():
    """演示：已知参数的逆滤波消除回波"""
    print("=" * 50)
    print("场景 1: 已知参数逆滤波消除")
    print("=" * 50)

    sr = 16000
    audio = AudioIO(sr)
    generator = EchoGenerator(sr)
    canceller = EchoCanceller(sr)
    evaluator = Evaluator()
    visualizer = Visualizer()

    # 1. 录制或加载语音
    filepath = "../data/recordings/test.wav"
    if os.path.exists(filepath):
        original, sr = audio.load(filepath)
    else:
        print("未找到录音文件，使用合成的测试信号")
        t = np.arange(0, 3, 1 / sr)
        original = np.sin(2 * np.pi * 440 * t) * 0.5
        original = original.astype(np.float32)

    original = AudioIO.normalize(original)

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

    # 5. 可视化
    visualizer.plot_comparison(original, echo_signal, cleaned, sr,
                               title=f"Known-Parameter Cancellation "
                                     f"(alpha={alpha}, delay={delay_sec}s)")


def demo_unknown_params():
    """演示：参数未知时的自适应回波消除"""
    print("=" * 50)
    print("场景 2: 自适应 LMS/NLMS 回波消除（参数未知）")
    print("=" * 50)

    sr = 16000
    generator = EchoGenerator(sr)
    canceller = EchoCancellerAdaptive(sr)
    evaluator = Evaluator()
    visualizer = Visualizer()

    # 使用合成信号
    t = np.arange(0, 3, 1 / sr)
    original = (np.sin(2 * np.pi * 440 * t) * 0.3 +
                np.sin(2 * np.pi * 880 * t) * 0.2)
    original = original.astype(np.float32)

    # 添加回波（参数对消除器"未知"）
    alpha, delay_sec = 0.5, 0.3
    echo_signal = generator.add_single_echo(original, alpha, delay_sec)

    # 估计延迟
    D_est = EchoCancellerAdaptive.estimate_delay_autocorr(echo_signal, sr)
    print(f"真实延迟: {int(delay_sec * sr)} samples, "
          f"估计延迟: {D_est} samples")

    # NLMS 自适应消除
    filter_order = D_est + 64  # 略大于延迟
    cleaned, error_curve = canceller.cancel(
        original, echo_signal, filter_order=filter_order,
        mu=0.5, algorithm="nlms"
    )

    # 跳过前 filter_order 个样本的暂态
    valid_start = filter_order
    mse_val = evaluator.mse(original[valid_start:], cleaned[valid_start:])
    imp = evaluator.snr_improvement(original[valid_start:],
                                    echo_signal[valid_start:],
                                    cleaned[valid_start:])
    print(f"MSE (稳态): {mse_val:.6f}")
    print(f"SNR improvement (稳态): {imp:.2f} dB")

    # 可视化
    visualizer.plot_comparison(original, echo_signal, cleaned, sr,
                               title="Adaptive NLMS Cancellation")
    visualizer.plot_error_curve(error_curve, sr,
                                title="NLMS Error Convergence")


if __name__ == "__main__":
    demo_known_params()
    demo_unknown_params()
