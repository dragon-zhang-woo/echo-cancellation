from echo_canceller import EchoCanceller
from scipy.io import wavfile
import numpy as np

# 1️⃣ 读取带回波信号
sr, echo_signal = wavfile.read("multi_echo.wav")

echo_signal = echo_signal.astype(float)
echo_signal = echo_signal / np.max(np.abs(echo_signal))

# 2️⃣ 初始化消除器
ec = EchoCanceller()

# 3️⃣ 参数估计（只能估计“主回波”）
alpha, D = ec.estimate_parameters(echo_signal, sr)

print("估计 alpha =", alpha)
print("估计 delay_samples =", D)
print("估计 delay_time =", D / sr, "秒")

# 4️⃣ 用估计参数做逆滤波
cleaned = ec.inverse_filter(echo_signal, alpha, D)

# 5️⃣ 保存结果
wavfile.write(
    "cleaned_multi_echo.wav",
    sr,
    (cleaned * 32767).astype(np.int16)
)

print("完成：cleaned_multi_echo.wav 已生成")