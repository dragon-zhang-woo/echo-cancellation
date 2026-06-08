# snr_analysis.py（修复长度不一致版本）

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# ---------- 1. 读取音频 ----------
sr1, original = wavfile.read("input_signal.wav")
sr2, echo = wavfile.read("echo_signal.wav")
sr3, cleaned = wavfile.read("cleaned_signal.wav")

# ---------- 2. 转 float ----------
original = original.astype(float)
echo = echo.astype(float)
cleaned = cleaned.astype(float)

# ---------- 3. 对齐长度（关键修复） ----------
min_len = min(len(original), len(echo), len(cleaned))

original = original[:min_len]
echo = echo[:min_len]
cleaned = cleaned[:min_len]

# ---------- 4. SNR函数 ----------
def snr(signal, noise):
    power_signal = np.sum(signal ** 2)
    power_noise = np.sum(noise ** 2)
    return 10 * np.log10(power_signal / power_noise)

# ---------- 5. 计算噪声 ----------
noise_before = echo - original
noise_after = cleaned - original

# ---------- 6. SNR计算 ----------
snr_before = snr(original, noise_before)
snr_after = snr(original, noise_after)
improvement = snr_after - snr_before

# ---------- 7. 输出结果 ----------
print("\n===== SNR RESULT =====")
print(f"SNR before cancellation: {snr_before:.2f} dB")
print(f"SNR after cancellation : {snr_after:.2f} dB")
print(f"Improvement            : {improvement:.2f} dB")

# ---------- 8. 可视化 ----------
plt.figure(figsize=(12,6))
plt.plot(original, label="Original")
plt.plot(echo, label="Echo", alpha=0.7)
plt.plot(cleaned, label="Cleaned", alpha=0.7)

plt.legend()
plt.title("Echo Cancellation SNR Analysis")
plt.xlabel("Sample")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()