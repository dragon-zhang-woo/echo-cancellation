# echo-cancellation

信号与系统综合探索实验 —— 实验二：回波产生与消除

---

## 实验目的

1. 系统的设计模拟
2. 系统特性的分析
3. 可逆滤波器的设计

---

## 实验内容

1. 录制一段自己的语音信号
2. 设计回波产生器对原始语音信号进行处理，使其产生回声
3. 根据回波产生器的参数，设计回波消除系统，对语音信号进行处理
4. 对处理后的语音信号进行回放，并与原始语音信号和带回声的语音信号进行对比
5. 调整参数，使回波消除效果达到最佳

---

## 核心数学模型

### 回波产生模型

单重回波（时域卷积）：

$$y[n] = x[n] + \alpha \cdot x[n - D]$$

其中：
- $\alpha$：衰减系数（$0 < \alpha < 1$）
- $D$：延迟采样点数，$D = \tau \cdot f_s$，$\tau$ 为延迟时间（秒），$f_s$ 为采样率

多重回波扩展：

$$y[n] = x[n] + \sum_{k=1}^{M} \alpha_k \cdot x[n - D_k]$$

系统函数：

$$H(z) = 1 + \alpha z^{-D}$$

### 回波消除模型（已知参数）

逆滤波器：

$$\hat{x}[n] = y[n] - \alpha \cdot \hat{x}[n - D]$$

逆系统函数：

$$G(z) = \frac{1}{H(z)} = \frac{1}{1 + \alpha z^{-D}}$$

稳定性条件：$|\alpha| < 1$（此时极点在单位圆内，逆系统稳定）

### 参数未知时的自适应消除（LMS 算法）

自适应滤波器权重更新：

$$w[n+1] = w[n] + \mu \cdot e[n] \cdot x[n]$$

误差信号：

$$e[n] = d[n] - w^T[n] \cdot x[n]$$

其中：
- $d[n]$：待学习目标。本实验中取回波分量 $d_{echo}[n] = y[n] - x[n]$
- $x[n]$：参考信号（原始信号）
- $w[n]$：$N$ 阶自适应滤波器权系数
- $\mu$：收敛步长（$0 < \mu < \frac{2}{\lambda_{\max}}$）
- $e[n]$：残余回波误差。消除后的输出为 $\hat{x}[n] = y[n] - w^T[n]x_{vec}[n]$

NLMS（归一化 LMS）改进：

$$w[n+1] = w[n] + \frac{\mu}{\epsilon + \|x[n]\|^2} \cdot e[n] \cdot x[n]$$

---

## 技术栈

| 工具/库  | 用途                   |
| -------- | ---------------------- |
| Python 3 | 主编程语言             |
| numpy    | 数值计算、数组操作     |
| scipy    | 信号处理、WAV 文件读写 |
| sounddevice | 实时录音与回放       |
| matplotlib | 时域/频域波形可视化  |
| soundfile   | 高质量音频文件读写   |
| imageio-ffmpeg | M4A 录音转 WAV      |
| python-docx | 生成 Word 实验报告 |

### 环境配置

```bash
pip install -r requirements.txt
```

### 常用命令

```bash
# 运行全部模块测试
python tests/test_modules.py

# 运行默认演示
python src/main.py

# 基于 my_voice.m4a 运行完整真实录音实验并生成 Word 报告
python scripts/run_voice_experiment.py
```

---

## 项目结构

```
echo-cancellation/
├── README.md                    # 项目说明与开发计划
├── requirements.txt             # Python 依赖
├── src/
│   ├── __init__.py
│   ├── audio_io.py              # 音频录制、播放、读写（成员B）
│   ├── echo_generator.py        # 回波产生器（成员C）
│   ├── echo_canceller.py        # 回波消除器（已知参数逆滤波 + 参数估计）（成员C）
│   ├── adaptive_filter.py       # LMS/NLMS 自适应滤波器核心（成员D）
│   ├── evaluator.py             # 效果评估与可视化（成员B、D）
│   └── main.py                  # 主程序入口（成员A）
├── data/
│   ├── recordings/              # 录制的原始语音
│   └── results/                 # 处理结果输出
├── tests/
│   └── test_modules.py          # 单元测试
├── scripts/
│   └── run_voice_experiment.py  # 真实录音实验、参数扫描、报告生成
└── docs/
    ├── report.md                # Markdown 实验报告（成员A汇总）
    └── 综合探索实验报告_张航晨.docx # 基于真实录音生成的 Word 报告
```

---

## 真实录音实验结果

已使用 `my_voice.m4a` 完成真实语音实验。脚本会先转码生成 `data/recordings/my_voice.wav`，再运行单重回波产生、已知参数 IIR/FIR 逆滤波消除、NLMS 自适应消除和参数扫描。

主要输出位于 `data/results/`：

| 文件 | 含义 |
| ---- | ---- |
| `voice_original.wav` | 转码、裁剪和归一化后的原始语音 |
| `voice_echo.wav` | 加入回波后的语音 |
| `voice_cleaned_iir.wav` | IIR 逆滤波消除结果 |
| `voice_cleaned_fir.wav` | FIR 近似逆滤波消除结果 |
| `voice_cleaned_nlms.wav` | NLMS 自适应消除结果 |
| `voice_*_comparison.png` | 时域和频域对比图 |
| `voice_adaptive_error_curve.png` | NLMS 误差收敛曲线 |
| `voice_parameter_scan.csv` | 参数扫描结果 |
| `voice_experiment_metrics.json` | 最终实验指标 |

本次真实录音实验最终选定参数为 `alpha=0.8`、`delay=0.1s`、`mu=0.2`、`filter_order=1664`。稳态指标显示：IIR 逆滤波 SNR 改善约 `143.30 dB`，FIR 近似逆滤波约 `37.98 dB`，NLMS 自适应消除约 `15.81 dB`。

---

## 模块接口规范

### 成员A：系统架构 & 集成

职责：技术选型、接口定义、代码集成、主流程编写、实验报告汇总。

### 成员B：信号采集与预处理

```python
class AudioIO:
    def record(self, duration_sec: float, sr: int = 16000) -> np.ndarray:
        """录制音频，返回 float32 数组，范围 [-1, 1]"""

    def play(self, signal: np.ndarray, sr: int = 16000) -> None:
        """播放音频"""

    def save(self, signal: np.ndarray, sr: int, filepath: str) -> None:
        """保存为 WAV 文件"""

    def load(self, filepath: str) -> tuple[np.ndarray, int]:
        """加载 WAV 文件，返回 (signal, sr)"""

    def normalize(self, signal: np.ndarray) -> np.ndarray:
        """幅度归一化到 [-1, 1]"""

    def trim_silence(self, signal: np.ndarray, sr: int,
                     threshold: float = 0.01) -> np.ndarray:
        """基于能量阈值裁剪静音段"""

class Visualizer:
    def plot_waveform(self, signal: np.ndarray, sr: int,
                      title: str = "") -> None:
        """绘制时域波形"""

    def plot_spectrum(self, signal: np.ndarray, sr: int,
                      title: str = "") -> None:
        """绘制频谱图"""

    def plot_comparison(self, original: np.ndarray,
                        echo: np.ndarray,
                        cleaned: np.ndarray,
                        sr: int) -> None:
        """三信号时域 + 频谱对比图"""
```

### 成员C：回波产生器与逆滤波器

```python
class EchoGenerator:
    def add_single_echo(self, signal: np.ndarray, sr: int,
                        alpha: float, delay_sec: float) -> np.ndarray:
        """添加单重回波 y[n] = x[n] + alpha * x[n-D]"""

    def add_multi_echo(self, signal: np.ndarray, sr: int,
                       params: list[tuple[float, float]]) -> np.ndarray:
        """添加多重回波，params = [(alpha1, delay1), ...]"""

    def add_reverberation(self, signal: np.ndarray, sr: int,
                          rt60: float = 0.5) -> np.ndarray:
        """添加混响效果（扩展功能）"""

class EchoCanceller:
    def inverse_filter(self, echo_signal: np.ndarray,
                       alpha: float, delay_samples: int) -> np.ndarray:
        """已知参数的逆滤波器消除回波
        x_hat[n] = y[n] - alpha * x_hat[n-D]"""

    def estimate_parameters(self, echo_signal: np.ndarray,
                            sr: int) -> tuple[float, int]:
        """通过倒谱分析 / 自相关法估计回波参数"""
```

### 成员D：自适应滤波器

```python
class AdaptiveFilter:
    def __init__(self, filter_order: int, mu: float):
        """初始化自适应滤波器"""

    def adapt(self, reference: np.ndarray,
              desired: np.ndarray,
              algorithm: str = "nlms") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """系统辨识接口
        返回 (estimated, residual, error_curve)"""

    def lms(self, reference: np.ndarray,
            desired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """LMS 自适应滤波
        返回 (residual, error_curve)"""

    def nlms(self, reference: np.ndarray,
             desired: np.ndarray,
             eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """归一化 LMS 自适应滤波"""

class EchoCancellerAdaptive:
    def cancel(self, reference: np.ndarray, echo_signal: np.ndarray,
               filter_order: int, mu: float,
               algorithm: str = "nlms") -> tuple[np.ndarray, np.ndarray]:
        """学习 echo_signal - reference 回波分量并从 echo_signal 中扣除
        返回 (cleaned_signal, error_curve)"""

    def estimate_delay_autocorr(self, signal: np.ndarray,
                                sr: int) -> int:
        """通过自相关法估计回波延迟 D"""
```

---

## 四人小组分工与开发计划

### 角色分配

| 角色             | 成员   | 核心职责                                       |
| ---------------- | ------ | ---------------------------------------------- |
| **组长/系统架构** | 成员 A | 架构设计、接口定义、模块集成、实验报告撰写     |
| **信号采集与预处理** | 成员 B | 录音模块、信号归一化、可视化、评价指标         |
| **回波产生与消除** | 成员 C | 回波发生器、逆滤波器、参数估计                 |
| **自适应滤波与优化** | 成员 D | LMS/NLMS 算法、盲消除、参数调优               |

---

### 第一阶段：理论学习与方案设计（第 1–2 天）

| 任务                                         | 负责人   | 交付物                               |
| -------------------------------------------- | -------- | ------------------------------------ |
| 复习信号与系统中卷积、系统函数、逆系统理论   | 全员     | 理论笔记                             |
| 学习 LMS / NLMS 自适应滤波算法原理           | 全员     | 算法理解文档                         |
| 确定技术栈，搭建项目骨架                     | 成员 A   | 项目目录结构、`requirements.txt`     |
| 定义各模块接口（输入/输出数据格式）          | 成员 A   | 接口文档（即本文档接口规范部分）     |
| 查找回波消除相关文献与开源实现               | 成员 C、D | 参考文献列表                         |
| 设计录音方案（采样率、量化位数、时长）       | 成员 B   | 录音方案说明                         |

---

### 第二阶段：核心模块并行开发（第 3–6 天）

#### 成员 B：信号采集与预处理

| 任务                                 | 预计耗时 |
| ------------------------------------ | -------- |
| 实现 `AudioIO.record()` 录音功能     | 半天     |
| 实现 `AudioIO.play()` / `save()` / `load()` | 半天 |
| 实现 `normalize()` 归一化处理        | 半天     |
| 实现 `trim_silence()` 静音裁剪      | 半天     |
| 实现 `Visualizer` 波形与频谱图绘制   | 1 天     |
| 实现 `Evaluator` MSE 和 SNR 计算     | 半天     |
| 录制 5 段以上不同语速/音调的测试语音 | 半天     |
| 编写本模块单元测试                   | 半天     |

#### 成员 C：回波产生器与逆滤波器

| 任务                                                   | 预计耗时 |
| ------------------------------------------------------ | -------- |
| 实现 `EchoGenerator.add_single_echo()`                 | 半天     |
| 实现 `EchoGenerator.add_multi_echo()`                  | 半天     |
| 实现 `EchoCanceller.inverse_filter()` 逆滤波器         | 1 天     |
| 逆滤波器稳定性分析与验证（$|\alpha| < 1$ 条件）      | 半天     |
| 实现 `estimate_parameters()` 倒谱分析 / 自相关法       | 1 天     |
| 扩展功能：`add_reverberation()` 混响效果               | 半天     |
| 编写本模块单元测试                                     | 半天     |

#### 成员 D：自适应滤波器

| 任务                                                       | 预计耗时 |
| ---------------------------------------------------------- | -------- |
| 实现 `AdaptiveFilter.lms()` — 标准 LMS 算法                | 1 天     |
| 实现 `AdaptiveFilter.nlms()` — 归一化 LMS（提高收敛速度）  | 半天     |
| 实现 `EchoCancellerAdaptive.cancel()` — 自适应回波消除封装 | 半天     |
| 实现 `estimate_delay_autocorr()` — 自相关法估计延迟 D      | 半天     |
| 研究步长 $\mu$ 和滤波器阶数 $N$ 对收敛性能的影响         | 1 天     |
| 不同场景对比测试（单回波/多回波，不同 $\alpha$, $\tau$） | 半天     |
| 编写本模块单元测试                                         | 半天     |

---

### 第三阶段：集成与系统测试（第 7–8 天）

| 任务                                             | 负责人     |
| ------------------------------------------------ | ---------- |
| 整合所有模块，编写 `main.py` 主流程              | 成员 A     |
| 端到端测试：录音 → 加回波 → 消除 → 回放         | 全员       |
| 已知参数逆滤波测试（单重回波 + 多重回波）        | 成员 C     |
| 未知参数 LMS/NLMS 自适应消除测试                 | 成员 D     |
| 计算客观评价指标（MSE、SNR 改善量）             | 成员 B、D  |
| 主观听音测试（MOS 评分，至少 3 人）             | 全员       |

**测试场景矩阵：**

| 场景 | 回波参数 | 消除方法 | 预期效果 |
| ---- | -------- | -------- | -------- |
| 1    | 单重回波 $\alpha=0.5$, $\tau=0.3$s | 逆滤波（已知参数） | 完美消除 |
| 2    | 单重回波 $\alpha=0.7$, $\tau=0.5$s | 逆滤波（已知参数） | 完美消除 |
| 3    | 多重回波 (0.5, 0.2s), (0.3, 0.5s) | 逆滤波（已知参数） | 接近完美 |
| 4    | 单重回波 $\alpha=0.5$, $\tau=0.3$s | LMS（参数未知）   | 收敛后消除 |
| 5    | 单重回波 $\alpha=0.5$, $\tau=0.3$s | NLMS（参数未知）  | 收敛更快   |
| 6    | 多重回波（参数未知）               | NLMS              | 验证鲁棒性 |

---

### 第四阶段：参数优化与报告撰写（第 9–10 天）

| 任务                                             | 负责人   |
| ------------------------------------------------ | -------- |
| 回波参数扫描：$\alpha \in \{0.3, 0.5, 0.8\}$，$\tau \in \{0.1, 0.3, 0.5\}$s | 成员 C |
| LMS 步长优化：$\mu \in \{0.001, 0.01, 0.1, 0.5\}$ | 成员 D |
| 滤波器阶数优化：$N \in \{32, 64, 128, 256\}$    | 成员 D   |
| 绘制参数优化对比曲线（收敛速度 vs 残余误差）     | 成员 D   |
| 整理实验数据、图表                               | 成员 B   |
| 撰写实验报告（含理论推导、实验过程、结果分析）   | 成员 A   |
| 代码最终整理、注释完善、提交                     | 全员     |

---

### 时间线总览

```
Phase 1: 理论学习           Day 1–2   ████████
Phase 2: 模块并行开发        Day 3–6   ████████████████
  ├─ 成员B: 录音/预处理/可视化          ████████████████
  ├─ 成员C: 回波产生/逆滤波/参数估计    ████████████████
  └─ 成员D: LMS/NLMS/盲消除            ████████████████
Phase 3: 集成与测试          Day 7–8   ████████
Phase 4: 优化与报告          Day 9–10  ████████
```

---

## 实验思考

### 如果回波产生系统的参数未知，如何消除回波？

这是本实验的核心挑战，有以下几种解决方案：

#### 1. 盲参数估计 + 逆滤波

通过信号分析手段估计回波参数 $(\alpha, D)$，再用逆滤波器消除：

**倒谱分析法（Cepstrum）**：
- 对带回波信号 $y[n]$ 求倒谱（$\log|\text{FFT}|$ 的逆变换）
- 倒谱域中 $D$ 对应的时间点会出现明显峰值
- 检测峰值位置即可估计延迟 $D$

**自相关法**：
- 计算 $y[n]$ 的自相关函数 $R_{yy}[k]$
- 在 $k = D$ 处出现显著峰值
- 峰值的相对幅度可用于估计 $\alpha$

#### 2. 自适应滤波（LMS / NLMS）

无需显式估计参数，让滤波器自动学习回波路径：

- 将原始信号作为参考输入 $x[n]$，将带回波信号与原始信号的差 $y[n]-x[n]$ 作为待学习的回波分量
- LMS 算法自动调整 FIR 滤波器权系数，使其逼近回波路径的冲激响应
- 权系数收敛后，用带回波信号减去估计回波，得到消除后的信号
- NLMS 通过归一化步长提高收敛速度和稳定性

#### 3. 频率域方法

- 回波在频谱上表现为周期性起伏（梳状滤波效应，comb filter）
- 对数幅度谱中纹波的周期对应 $1/D$
- 通过 FFT 后检测纹波频率间隔可估计 $D$

#### 4. 方法对比

| 方法           | 优点                     | 缺点                         |
| -------------- | ------------------------ | ---------------------------- |
| 倒谱分析 + 逆滤波 | 计算快，结果直观       | 噪声敏感，多回波时性能下降   |
| 自相关 + 逆滤波   | 简单可靠               | 仅对单回波效果好             |
| LMS 自适应     | 无需参数估计，实时性好   | 收敛慢，步长选择敏感         |
| NLMS 自适应    | 收敛快，对输入幅度不敏感 | 计算量略大于 LMS             |

**推荐策略**：先用自相关法粗估 $D$ 确定滤波器阶数范围，再用 NLMS 自适应滤波实现精确消除。

---

## 交付物清单

- [x] 项目源代码（含注释）
- [x] 真实原始语音文件：`my_voice.m4a`
- [x] 转码后的实验输入：`data/recordings/my_voice.wav`
- [x] 带回波语音文件：`data/results/voice_echo.wav`
- [x] 消除回波后的语音文件：`voice_cleaned_iir.wav`、`voice_cleaned_fir.wav`、`voice_cleaned_nlms.wav`
- [x] 对比波形图（时域 + 频谱）：`data/results/voice_*_comparison.png`
- [x] 客观评价指标（MSE、SNR 改善量）：`data/results/voice_experiment_metrics.json`
- [x] 参数优化结果：`data/results/voice_parameter_scan.csv`、`data/results/voice_parameter_scan.png`
- [x] 实验报告（Word）：`docs/综合探索实验报告_张航晨.docx`
- [x] 小组分工说明：已写入报告，除本人外其余成员保留“待填写”
- [ ] 主观听音测试结果（MOS 评分）：需小组成员实际回放后补充
- [ ] PDF 版报告：如课程要求 PDF，可由 Word 报告另行导出

---

## Git 协作规范

1. **分支管理**：成员 A/B/C/D 分别在 `worktree-A`、`worktree-B`、`worktree-C`、`worktree-D` 分支开发
2. **提交规范**：每次提交信息格式为 `[模块名] 简要描述`，例如 `[echo_generator] 实现单重回波生成`
3. **合并流程**：各成员在各自分支开发完成后，由成员 A 在 `main` 分支进行集成
4. **代码审查**：合并前至少一位其他成员进行 Review

---

## 参考资料

1. A. V. Oppenheim, "Discrete-Time Signal Processing", 3rd Edition, Chapter 8 (Echo Cancellation & Adaptive Filtering)
2. S. Haykin, "Adaptive Filter Theory", 5th Edition, Chapter 6 (LMS Algorithm)
3. B. Widrow et al., "Adaptive Noise Cancelling: Principles and Applications", Proceedings of the IEEE, 1975
4. ITU-T G.168, "Digital Network Echo Cancellers"
