# 文件: echo_canceller.py
import numpy as np
from scipy.io import wavfile
from scipy.signal import correlate

class EchoCanceller:
    def inverse_filter(self, echo_signal, alpha, delay_samples):
        """
        简单逆滤波消除回波
        y[n] = x[n] + alpha * x[n-delay]
        逆滤波: x[n] = y[n] - alpha * x[n-delay]
        """
        output = np.copy(echo_signal)
        for i in range(delay_samples, len(echo_signal)):
            output[i] -= alpha * output[i - delay_samples]
        max_val = np.max(np.abs(output))
        if max_val > 1:
            output /= max_val
        return output

    def estimate_parameters(self, echo_signal, sample_rate):
        """
        使用自相关估计回波参数
        返回 alpha 和 delay_samples
        """
        corr = correlate(echo_signal, echo_signal, mode='full')
        corr = corr[len(corr)//2:]  # 保留非负延迟部分
        min_delay = int(0.05 * sample_rate)  # 最小延迟0.05秒
        peak_index = np.argmax(corr[min_delay:]) + min_delay
        alpha = corr[peak_index] / corr[0]
        return alpha, peak_index