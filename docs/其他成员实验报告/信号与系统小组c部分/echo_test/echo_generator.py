# 文件: echo_generator.py
import numpy as np
from scipy.io import wavfile

class EchoGenerator:
    def add_single_echo(self, signal, sample_rate, alpha=0.5, delay_sec=0.2):
        delay_samples = int(delay_sec * sample_rate)
        output = np.zeros(len(signal) + delay_samples)
        output[:len(signal)] = signal
        output[delay_samples:] += alpha * signal
        max_val = np.max(np.abs(output))
        if max_val > 1:
            output /= max_val
        return output

    def add_multi_echo(self, signal, sample_rate, params):
        """
        params: [(alpha1, delay1), (alpha2, delay2), ...]
        """
        max_delay = max(int(delay*sample_rate) for alpha, delay in params)
        output = np.zeros(len(signal) + max_delay)
        output[:len(signal)] = signal
        for alpha, delay in params:
            delay_samples = int(delay * sample_rate)
            output[delay_samples:delay_samples+len(signal)] += alpha * signal
        max_val = np.max(np.abs(output))
        if max_val > 1:
            output /= max_val
        return output