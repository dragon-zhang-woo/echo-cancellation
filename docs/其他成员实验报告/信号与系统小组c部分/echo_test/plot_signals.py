import matplotlib.pyplot as plt
from scipy.io import wavfile

# 1. 读取音频文件
sr_input, input_signal = wavfile.read("input_signal.wav")
sr_echo, echo_signal = wavfile.read("multi_echo.wav")
sr_clean, cleaned_signal = wavfile.read("cleaned_signal.wav")

# 确保采样率一致
if not (sr_input == sr_echo == sr_clean):
    raise ValueError("三个音频采样率不一致！")

# 2. 创建时间轴
import numpy as np
time_input = np.arange(len(input_signal)) / sr_input
time_echo = np.arange(len(echo_signal)) / sr_echo
time_clean = np.arange(len(cleaned_signal)) / sr_clean

# 3. 绘图
plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(time_input, input_signal, color='blue')
plt.title("Original Signal")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")

plt.subplot(3, 1, 2)
plt.plot(time_echo, echo_signal, color='red')
plt.title("Echo Signal")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")

plt.subplot(3, 1, 3)
plt.plot(time_clean, cleaned_signal, color='green')
plt.title("After Echo Cancellation")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()