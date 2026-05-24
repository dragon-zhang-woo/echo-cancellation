"""音频录制、播放、读写 —— 成员B 负责"""

import numpy as np
import soundfile as sf


class AudioIO:
    """音频输入输出：录制、播放、加载、保存"""

    def __init__(self, sr: int = 16000):
        self.sr = sr

    def record(self, duration_sec: float) -> np.ndarray:
        """录制音频，返回 float32 数组，范围 [-1, 1]"""
        import sounddevice as sd
        print(f"录音中... {duration_sec} 秒")
        signal = sd.rec(int(duration_sec * self.sr), samplerate=self.sr,
                        channels=1, dtype='float32')
        sd.wait()
        print("录音完成")
        return signal.flatten()

    def play(self, signal: np.ndarray) -> None:
        """播放音频"""
        import sounddevice as sd
        sd.play(signal, self.sr)
        sd.wait()

    def save(self, signal: np.ndarray, filepath: str) -> None:
        """保存为 WAV 文件"""
        sf.write(filepath, signal, self.sr)

    def load(self, filepath: str) -> tuple[np.ndarray, int]:
        """加载 WAV 文件，返回 (signal, sr)"""
        signal, sr = sf.read(filepath)
        return signal, sr

    @staticmethod
    def normalize(signal: np.ndarray) -> np.ndarray:
        """幅度归一化到 [-1, 1]"""
        max_val = np.max(np.abs(signal))
        if max_val > 0:
            return signal / max_val
        return signal

    @staticmethod
    def trim_silence(signal: np.ndarray, sr: int,
                     threshold: float = 0.01) -> np.ndarray:
        """基于能量阈值裁剪首尾静音段"""
        energy = np.abs(signal)
        non_silent = np.where(energy > threshold)[0]
        if len(non_silent) == 0:
            return signal
        start, end = non_silent[0], non_silent[-1]
        return signal[start:end + 1]
