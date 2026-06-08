# main_test.py
import numpy as np
from scipy.io import wavfile
from echo_generator import EchoGenerator
from echo_canceller import EchoCanceller

# 1️⃣ 读取原始音频
sample_rate, signal = wavfile.read("input_signal.wav")

# 如果是立体声，取单通道
if len(signal.shape) > 1:
    signal = signal[:,0]

# 转换为浮点数，范围[-1,1]
signal = signal / np.max(np.abs(signal))

# 2️⃣ 生成带回波的音频
generator = EchoGenerator()
echo_signal = generator.add_single_echo(signal, sample_rate, alpha=0.5, delay_sec=0.3)

# 保存带回波的音频
wavfile.write("echo_signal.wav", sample_rate, (echo_signal * 32767).astype(np.int16))

# 3️⃣ 用逆滤波消除回波
canceller = EchoCanceller()
delay_samples = int(0.3 * sample_rate)
cleaned_signal = canceller.inverse_filter(echo_signal, alpha=0.5, delay_samples=delay_samples)

# 保存消除回波后的音频
wavfile.write("cleaned_signal.wav", sample_rate, (cleaned_signal * 32767).astype(np.int16))

print("处理完成！查看 echo_signal.wav 和 cleaned_signal.wav")