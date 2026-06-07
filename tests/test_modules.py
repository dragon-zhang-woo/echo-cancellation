"""Unit tests for echo cancellation modules"""

import sys
import os
import subprocess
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


def test_multi_echo_generation():
    sr = 16000
    gen = EchoGenerator(sr)

    signal = np.zeros(sr, dtype=np.float32)
    signal[0] = 1.0

    params = [(0.5, 0.1), (0.25, 0.2)]
    multi_echo = gen.add_multi_echo(signal, params)

    D1 = int(0.1 * sr)
    D2 = int(0.2 * sr)
    assert np.isclose(multi_echo[0], 1.0)
    assert np.isclose(multi_echo[D1], 0.5)
    assert np.isclose(multi_echo[D2], 0.25)

    print("[PASS] Multi-echo generation")


def test_inverse_filter_fir():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCanceller(sr)

    rng = np.random.RandomState(7)
    original = (rng.randn(sr * 2) * 0.1).astype(np.float32)

    alpha, delay_sec = 0.5, 0.1
    D = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha, delay_sec)
    cleaned = canceller.inverse_filter_fir(echo, alpha, D)

    mse = Evaluator.mse(original[D:], cleaned[D:])
    assert mse < 1e-5, f"FIR inverse approximation MSE too large: {mse}"

    print(f"[PASS] FIR inverse filter (MSE={mse:.2e})")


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


def test_lms_nlms_comparison():
    sr = 16000
    gen = EchoGenerator(sr)
    canceller = EchoCancellerAdaptive(sr)

    rng = np.random.RandomState(99)
    original = (rng.randn(sr * 2) * 0.1).astype(np.float32)

    alpha, delay_sec = 0.5, 0.05
    D = int(delay_sec * sr)
    echo = gen.add_single_echo(original, alpha, delay_sec)
    filter_order = D + 32

    _, lms_error = canceller.cancel(
        original, echo, filter_order=filter_order,
        mu=0.001, algorithm="lms"
    )
    _, nlms_error = canceller.cancel(
        original, echo, filter_order=filter_order,
        mu=0.1, algorithm="nlms"
    )

    steady = len(original) * 3 // 4
    lms_objective = np.mean(lms_error[steady:])
    nlms_objective = np.mean(nlms_error[steady:])
    assert nlms_objective < lms_objective, (
        "NLMS should reduce the adaptive-filter objective faster than LMS: "
        f"nlms={nlms_objective}, lms={lms_objective}"
    )

    print(f"[PASS] LMS/NLMS comparison "
          f"(LMS objective={lms_objective:.4f}, "
          f"NLMS objective={nlms_objective:.4f})")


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


def test_main_script_runs():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    result = subprocess.run(
        [sys.executable, "src/main.py"],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        timeout=90
    )
    assert result.returncode == 0, result.stderr

    expected_outputs = [
        "known_original.wav",
        "known_echo.wav",
        "known_cleaned.wav",
        "known_comparison.png",
        "adaptive_original.wav",
        "adaptive_echo.wav",
        "adaptive_cleaned.wav",
        "adaptive_comparison.png",
        "adaptive_error_curve.png",
    ]
    for filename in expected_outputs:
        path = os.path.join(repo_root, "data", "results", filename)
        assert os.path.exists(path), f"Missing output artifact: {filename}"

    print("[PASS] Main script runs and writes result artifacts")


if __name__ == "__main__":
    test_echo_generator()
    test_inverse_filter()
    test_multi_echo_generation()
    test_inverse_filter_fir()
    test_adaptive_filter()
    test_lms_nlms_comparison()
    test_parameter_estimation()
    test_snr_metrics()
    test_main_script_runs()
    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)
