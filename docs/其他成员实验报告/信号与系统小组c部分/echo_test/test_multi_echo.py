# 文件: test_multi_echo.py
from scipy.io import wavfile
from echo_generator import EchoGenerator
import numpy as np

# 读取原始音频
sr, signal = wavfile.read("input_signal.wav")

# 转成float并归一化
signal = signal.astype(float)
signal = signal / max(abs(signal))

eg = EchoGenerator()

# 生成多重回波
echo_signal = eg.add_multi_echo(
    signal,
    sr,
    [
        (0.5, 0.2),  # 0.2秒后回波，衰减0.5
        (0.3, 0.5)   # 0.5秒后回波，衰减0.3
    ]
)

# 保存多重回波音频
wavfile.write(
    "multi_echo.wav",
    sr,
    (echo_signal * 32767).astype("int16")
)

print("完成多重回波生成 → multi_echo.wav")