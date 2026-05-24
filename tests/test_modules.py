"""Unit tests for echo cancellation modules"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from echo_generator import EchoGenerator
from echo_canceller import EchoCanceller
from adaptive_filter import EchoCancellerAdaptive
from evaluator import Evaluator


def test_echo_generator():
    sr = 16000
    gen = EchoGenerator(sr)

    t = np.arange(0, 1, 1 / sr)
    signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    echo = gen.add_single_echo(signal, alpha=0.5, delay_sec=0.1)
    assert echo.shape == signal.shape, "Output shape mismatch"
    assert np.max(np.abs(echo)) > np.max(np.abs(signal)), \
        "Echo signal should have larger amplitude"

    params = [(0.5, 0.1), (0.3, 0.2)]
    multi_echo = gen.add_multi_echo(signal, params)
    assert multi_echo.shape == signal.shape

    print("[PASS] EchoGenerator")


def test_inverse_filter():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCanceller(sr)

    t = np.arange(0, 2, 1 / sr)
    original = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    alpha, delay_sec = 0.5, 0.1
    D = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha, delay_sec)
    cleaned = canceller.inverse_filter(echo, alpha, D)

    mse = Evaluator.mse(original[D:], cleaned[D:])
    assert mse < 1e-6, f"Inverse filter should nearly perfectly recover, MSE={mse}"

    print(f"[PASS] EchoCanceller (MSE={mse:.2e})")


def test_adaptive_filter():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCancellerAdaptive(sr)

    # Use white noise for better convergence behaviour
    t = np.arange(0, 2, 1 / sr)
    rng = np.random.RandomState(42)
    original = rng.randn(len(t)).astype(np.float32) * 0.1

    alpha, delay_sec = 0.5, 0.1
    D = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha, delay_sec)

    # Use known delay for filter order (parameter estimation tested separately)
    filter_order = D + 64

    cleaned, error_curve = canceller.cancel(
        original, echo, filter_order=filter_order,
        mu=0.1, algorithm="nlms"
    )

    steady = len(cleaned) * 3 // 4
    steady_mse = Evaluator.mse(original[steady:], cleaned[steady:])
    assert steady_mse < 0.01, f"NLMS steady-state MSE too large: {steady_mse}"

    print(f"[PASS] AdaptiveFilter (steady-state MSE={steady_mse:.4f})")


def test_parameter_estimation():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCanceller(sr)

    t = np.arange(0, 3, 1 / sr)
    rng = np.random.RandomState(123)
    original = rng.randn(len(t)).astype(np.float32) * 0.1

    alpha_true, delay_sec = 0.5, 0.1
    D_true = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha_true, delay_sec)

    D_est = canceller.estimate_delay_autocorr(echo)
    tolerance = int(0.01 * sr)
    assert abs(D_est - D_true) <= tolerance, \
        f"Delay estimate error too large: true={D_true}, estimated={D_est}"

    alpha_est = canceller.estimate_alpha(echo, D_est)
    assert abs(alpha_est - alpha_true) < 0.2, \
        f"Alpha estimate error: true={alpha_true}, estimated={alpha_est:.3f}"

    print(f"[PASS] Parameter estimation (D: {D_true}->{D_est}, "
          f"alpha: {alpha_true}->{alpha_est:.3f})")


def test_snr_metrics():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCanceller(sr)

    t = np.arange(0, 2, 1 / sr)
    original = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    alpha, delay_sec = 0.5, 0.1
    D = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha, delay_sec)
    cleaned = canceller.inverse_filter(echo, alpha, D)

    imp = Evaluator.snr_improvement(original, echo, cleaned)
    assert imp > 10, f"SNR improvement too low: {imp:.2f} dB"

    print(f"[PASS] Evaluator metrics (SNR improvement={imp:.2f} dB)")


if __name__ == "__main__":
    test_echo_generator()
    test_inverse_filter()
    test_adaptive_filter()
    test_parameter_estimation()
    test_snr_metrics()
    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
