# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Signal & Systems course experiment — Echo Generation and Cancellation. Python DSP project with two echo removal approaches: (1) inverse filtering with known parameters, (2) adaptive filtering (LMS/NLMS) when parameters are unknown.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests
python tests/test_modules.py

# Run demo (two scenarios: known-param inverse filter + adaptive NLMS)
python src/main.py
```

## Architecture

Two parallel processing pipelines share the same `AudioIO` and `Evaluator`/`Visualizer` utilities:

**Pipeline 1 — Known parameters (inverse filter):**
```
original → EchoGenerator.add_single_echo() → echo_signal
echo_signal → EchoCanceller.inverse_filter(alpha, D) → cleaned
```

**Pipeline 2 — Unknown parameters (adaptive):**
```
original → EchoGenerator.add_single_echo() → echo_signal
original (reference) + echo_signal → EchoCancellerAdaptive.cancel() → cleaned + error_curve
```

### Data flow

- `EchoGenerator` constructs echo via time-domain shift-add: `y[n] = x[n] + α*x[n-D]`. Works in `float64` internally, returns `float32`.
- `EchoCanceller.inverse_filter()` is an **IIR** recursive filter: `x̂[n] = y[n] - α*x̂[n-D]`. Stable only when `|α| < 1`. Also provides `inverse_filter_fir()` as a truncated FIR approximation that avoids the IIR recursion entirely.
- `EchoCancellerAdaptive.cancel()` wraps `AdaptiveFilter` which runs sample-by-sample NLMS or LMS. The reference signal is the original clean audio; the adaptive target is the echo component `echo_signal - reference`. The estimated echo is subtracted from `echo_signal`; `error_curve` is the residual echo energy, not the cleaned waveform.
- `Evaluator.snr_improvement()` computes SNR_after - SNR_before where "noise" is defined as the difference from original.
- `AudioIO.record()` lazy-imports `sounddevice` to avoid forcing the dependency when only file I/O is needed.

### Two echo-canceller classes (important distinction)

`EchoCanceller` (in `echo_canceller.py`) — for **known parameters**:
- `inverse_filter()` — IIR recursive cancellation
- `inverse_filter_fir()` — FIR approximation (20-term truncation of the IIR expansion)
- `estimate_delay_autocorr()`, `estimate_delay_cepstrum()`, `estimate_alpha()` — blind parameter estimation

`EchoCancellerAdaptive` (in `adaptive_filter.py`) — for **unknown parameters**:
- Wraps `AdaptiveFilter` with `cancel()` convenience method
- Exposes `estimate_delay_autocorr()` as a convenience wrapper around `EchoCanceller`

### Key implementation details

- Default sample rate: **16000 Hz** throughout all modules. This is set per-instance via constructor.
- The IIR inverse filter uses **previous cleaned samples** (not previous echo samples) in its recursion — this is what makes it an exact inverse of `H(z) = 1 + αz^(-D)`.
- Adaptive cancellation learns the echo path, then subtracts the estimated echo from the echo-corrupted signal. Do not treat the LMS/NLMS error of the full echo-corrupted signal as the cleaned output.
- NLMS is the default algorithm in `EchoCancellerAdaptive.cancel()` because it handles varying input power better than plain LMS.
- Parameter estimation via autocorrelation only works reliably on **noise-like signals** (white noise, speech). Pure tones produce ambiguous autocorrelation peaks because the periodicity of the tone itself creates peaks at every fundamental period.
- The first `filter_order` samples of adaptive filter output are transient and should be excluded from MSE/SNR calculations (see `valid_start` in `main.py`).

### Team workflow (4-person squad)

- **Member A** (architecture/integration): `main.py`, `__init__.py`, report
- **Member B** (audio I/O & visualization): `audio_io.py`, `evaluator.py` (Visualizer part)
- **Member C** (echo generation & known-param cancellation): `echo_generator.py`, `echo_canceller.py`
- **Member D** (adaptive filtering): `adaptive_filter.py`, `evaluator.py` (Evaluator part)

Branch mapping: A→`worktree-A`, B→`worktree-B`, C→`worktree-C`, D→`worktree-D`. Integration on `main`.

Commit format: `[module_name] brief description` (e.g., `[echo_generator] implement single echo`).
