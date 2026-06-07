# 综合探索实验二：回波产生与消除实验报告

## 一、问题描述

本实验围绕语音信号中的回波产生与消除展开。首先录制或生成一段原始语音信号，再通过回波产生器构造带回波信号，最后分别使用已知参数的逆滤波器和未知参数下的 LMS/NLMS 自适应滤波器进行回波消除，并从主观听感、时域波形、频谱以及客观评价指标等角度对消除效果进行分析。

实验目标包括：

1. 掌握离散时间系统的建模方法，理解回波系统的时域差分模型和系统函数。
2. 根据已知回波参数设计稳定的逆滤波器，实现单重回波的精确消除。
3. 在回波参数未知时，使用 LMS/NLMS 自适应滤波算法学习回波路径。
4. 通过 MSE、SNR 改善量、误差收敛曲线和听音评价比较不同方法的效果。

## 二、问题分析与解决思路

### 2.1 回波产生模型

单重回波可表示为：

```text
y[n] = x[n] + alpha * x[n-D]
```

其中 `x[n]` 为原始信号，`y[n]` 为带回波信号，`alpha` 为回波衰减系数，`D` 为延迟采样点数，且 `D = delay_sec * fs`。该系统函数为：

```text
H(z) = 1 + alpha * z^(-D)
```

多重回波是在单重回波基础上叠加多个不同延迟和衰减的回波分量：

```text
y[n] = x[n] + sum(alpha_k * x[n-D_k])
```

### 2.2 已知参数逆滤波

当回波参数 `alpha` 和 `D` 已知时，可构造逆系统：

```text
G(z) = 1 / (1 + alpha * z^(-D))
```

实际实现中使用 IIR 递归形式：

```text
x_hat[n] = y[n] - alpha * x_hat[n-D]
```

注意这里递推项必须使用已经恢复出的 `x_hat[n-D]`，而不是直接使用 `y[n-D]`。当 `|alpha| < 1` 时，逆系统稳定。项目中还提供了 FIR 截断近似方法，用有限项级数近似 IIR 逆滤波器，便于对比稳定性和误差。

### 2.3 参数未知时的自适应滤波

未知回波参数时，实验采用自适应滤波思路。以原始信号作为参考输入 `reference`，以 `echo_signal - reference` 作为待学习的回波分量 `desired_echo`。自适应滤波器先估计回波路径输出，再从带回波信号中减去估计回波，得到消除后的语音。

LMS 更新公式为：

```text
w[n+1] = w[n] + mu * e[n] * x_vec[n]
e_echo[n] = d_echo[n] - w[n]^T * x_vec[n]
```

NLMS 在 LMS 基础上用输入能量归一化步长：

```text
w[n+1] = w[n] + mu / (eps + ||x_vec[n]||^2) * e_echo[n] * x_vec[n]
```

NLMS 对输入幅度变化更稳健，因此作为本实验未知参数场景的默认方法。`error_curve` 记录的是残余回波能量收敛曲线；评价自适应滤波效果时，需要跳过前 `filter_order` 个样本，因为这一段属于滤波器权重尚未收敛的暂态区间。

## 三、实验代码

项目代码按模块拆分：

| 文件 | 主要功能 |
| --- | --- |
| `src/audio_io.py` | 音频录制、播放、加载、保存、归一化和静音裁剪 |
| `src/echo_generator.py` | 单重回波、多重回波和简化混响生成 |
| `src/echo_canceller.py` | 已知参数 IIR 逆滤波、FIR 近似逆滤波、参数估计 |
| `src/adaptive_filter.py` | LMS/NLMS 自适应滤波及封装 |
| `src/evaluator.py` | MSE、SNR、SNR 改善量和可视化 |
| `src/main.py` | 端到端演示和结果保存 |

关键代码如下。

单重回波生成：

```python
D = int(delay_sec * self.sr)
echo = np.zeros_like(signal)
echo[D:] = signal[:-D]
return signal + alpha * echo
```

已知参数 IIR 逆滤波：

```python
cleaned = echo_signal.copy().astype(np.float64)
for n in range(delay_samples, len(cleaned)):
    cleaned[n] = echo_signal[n] - alpha * cleaned[n - delay_samples]
return cleaned.astype(np.float32)
```

NLMS 自适应滤波：

```python
desired_echo = echo_signal - reference
estimated_echo, _, error_curve = adaptive_filter.adapt(
    reference, desired_echo, algorithm="nlms"
)
cleaned = echo_signal - estimated_echo
```

## 四、实验结果

自动测试覆盖了回波生成、逆滤波、自适应滤波、参数估计、评价指标和主程序运行。测试命令：

```bash
python tests/test_modules.py
```

演示命令：

```bash
python src/main.py
```

运行主程序后，结果会保存到 `data/results/`，包括：

| 输出文件 | 含义 |
| --- | --- |
| `known_original.wav` | 已知参数实验的原始信号 |
| `known_echo.wav` | 已知参数实验的带回波信号 |
| `known_cleaned.wav` | 已知参数逆滤波后的信号 |
| `known_comparison.png` | 已知参数场景时域/频域对比图 |
| `adaptive_original.wav` | 自适应实验的原始信号 |
| `adaptive_echo.wav` | 自适应实验的带回波信号 |
| `adaptive_cleaned.wav` | NLMS 消除后的信号 |
| `adaptive_comparison.png` | 自适应场景时域/频域对比图 |
| `adaptive_error_curve.png` | NLMS 误差收敛曲线 |

典型自动测试结果如下：

| 场景 | 评价指标 | 结果说明 |
| --- | --- | --- |
| 单重回波 + IIR 逆滤波 | MSE 接近 `1e-15` | 已知参数下几乎完全恢复 |
| 单重回波 + FIR 近似逆滤波 | MSE 小于 `1e-5` | 截断近似有效，但不如 IIR 精确 |
| 单重回波 + NLMS | 稳态 SNR 改善大于 `20 dB` | 权重收敛后可明显削弱回波 |
| 参数估计 | 延迟误差小于 10 ms | 对白噪声/语音类信号可靠 |
| SNR 改善 | 大于 10 dB | 消除后噪声分量显著降低 |

### 4.1 参数优化分析

计划扫描参数如下：

| 参数 | 取值 |
| --- | --- |
| 回波衰减 `alpha` | `0.3, 0.5, 0.8` |
| 延迟 `delay_sec` | `0.1, 0.3, 0.5` 秒 |
| LMS/NLMS 步长 `mu` | `0.001, 0.01, 0.1, 0.5` |
| 滤波器阶数 `filter_order` | `32, 64, 128, 256` |

观察规律：

1. `alpha` 越大，回波越明显，逆滤波和自适应滤波后的残余误差也更容易放大。
2. 延迟越长，所需滤波器阶数越高，自适应算法收敛时间也更长。
3. LMS 对步长较敏感，步长过小收敛慢，过大可能震荡。
4. NLMS 通过输入能量归一化，通常比 LMS 更稳定，适合作为默认方案。

### 4.2 主观听音评价

主观评价采用 1 到 5 分 MOS 表：

| 信号类型 | 成员A | 成员B | 成员C | 成员D | 平均分 |
| --- | --- | --- | --- | --- | --- |
| 原始信号 |  |  |  |  |  |
| 带回波信号 |  |  |  |  |  |
| 逆滤波消除后 |  |  |  |  |  |
| NLMS 消除后 |  |  |  |  |  |

评分标准：5 分表示非常清晰，1 分表示回波或失真严重。最终提交前应至少使用 3 段真实语音进行听音评分。

## 五、结论

本实验完成了回波产生、已知参数逆滤波消除和未知参数自适应消除三部分功能。已知参数场景下，IIR 逆滤波器能够利用正确的递归结构几乎完全恢复原始信号；FIR 截断近似也能取得较好效果，但精度受截断阶数限制。未知参数场景下，NLMS 能够通过参考信号和误差信号自动学习回波路径，在稳态阶段显著降低残余回波。

实验还表明，自相关参数估计适合白噪声和语音类信号，但对纯音容易出现峰值歧义。因此在测试参数估计或自适应收敛性能时，应优先使用语音或带随机扰动的测试信号，而不是单一频率正弦波。

## 六、收获与感想

成员 A：通过系统集成过程，进一步理解了模块化设计的重要性。回波产生、消除、评价和可视化需要清晰的数据接口，才能保证主程序稳定运行。

成员 B：通过音频读写和可视化实现，熟悉了语音信号在时域、频域中的表现形式，也理解了客观指标和主观听感需要结合分析。

成员 C：通过回波生成和逆滤波实现，加深了对系统函数、逆系统和稳定性条件的理解，尤其是 IIR 递归实现中历史恢复信号的重要性。

成员 D：通过 LMS/NLMS 实现与调参，理解了步长、滤波器阶数和输入能量对收敛速度的影响，也认识到 NLMS 在实际信号中更稳健。

## 七、创新点

1. 同时实现已知参数逆滤波和未知参数自适应滤波，便于比较模型驱动方法与数据驱动方法。
2. 增加 FIR 近似逆滤波作为 IIR 方法的对照，有助于分析稳定性和截断误差。
3. 主程序自动保存音频、对比图和误差曲线，方便复现实验和撰写报告。
4. 测试中区分纯音与噪声/语音类信号，避免将自相关峰值歧义误判为算法错误。

## 八、小组分工

| 学号 | 姓名 | 分工 |
| --- | --- | --- |
| 待填写 | 成员 A | 系统架构、主程序集成、报告汇总 |
| 待填写 | 成员 B | 音频 I/O、信号预处理、可视化、评价指标 |
| 待填写 | 成员 C | 回波产生、逆滤波、参数估计 |
| 待填写 | 成员 D | LMS/NLMS 自适应滤波、参数优化 |

## 九、参考文献

1. A. V. Oppenheim, Discrete-Time Signal Processing, 3rd Edition.
2. S. Haykin, Adaptive Filter Theory, 5th Edition.
3. B. Widrow et al., "Adaptive Noise Cancelling: Principles and Applications", Proceedings of the IEEE, 1975.
4. ITU-T G.168, Digital Network Echo Cancellers.
