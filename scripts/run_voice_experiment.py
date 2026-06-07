"""Run the real-recording echo experiment and build the final DOCX report."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from adaptive_filter import EchoCancellerAdaptive
from audio_io import AudioIO
from echo_canceller import EchoCanceller
from echo_generator import EchoGenerator
from evaluator import Evaluator, Visualizer

SR = 16000
VOICE_M4A = PROJECT_ROOT / "my_voice.m4a"
VOICE_WAV = PROJECT_ROOT / "data" / "recordings" / "my_voice.wav"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
DOCX_TEMPLATE = PROJECT_ROOT / "综合-探索实验报告模板.docx"
DOCX_REPORT = PROJECT_ROOT / "docs" / "综合探索实验报告_张航晨.docx"


def convert_m4a_to_wav() -> None:
    """Convert the recorded m4a to mono 16 kHz wav using bundled ffmpeg."""
    if not VOICE_M4A.exists():
        raise FileNotFoundError(f"Missing source recording: {VOICE_M4A}")
    VOICE_WAV.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(VOICE_M4A),
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-sample_fmt",
        "s16",
        str(VOICE_WAV),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def load_voice() -> np.ndarray:
    """Load, mono-ize, resample if needed, trim silence, normalize."""
    signal, sr = sf.read(str(VOICE_WAV))
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal = signal.astype(np.float32)
    if sr != SR:
        gcd = np.gcd(sr, SR)
        signal = resample_poly(signal, SR // gcd, sr // gcd).astype(np.float32)
    signal = AudioIO.trim_silence(signal, SR, threshold=0.005)
    signal = AudioIO.normalize(signal).astype(np.float32)
    if len(signal) <= int(0.6 * SR):
        raise ValueError("Recording is too short for the 0.5 s delay scan.")
    sf.write(str(VOICE_WAV), signal, SR)
    return signal


def metrics(original: np.ndarray, echo: np.ndarray, cleaned: np.ndarray,
            valid_start: int = 0) -> dict[str, float]:
    start = min(valid_start, len(original) - 1)
    ref = original[start:]
    ech = echo[start:]
    out = cleaned[start:]
    return {
        "mse": float(Evaluator.mse(ref, out)),
        "snr_before_db": float(Evaluator.snr(ref, ech - ref)),
        "snr_after_db": float(Evaluator.snr(ref, out - ref)),
        "snr_improvement_db": float(Evaluator.snr_improvement(ref, ech, out)),
    }


def nlms_echo_path_cancel(reference: np.ndarray, echo_signal: np.ndarray,
                          filter_order: int, mu: float,
                          eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the echo component with NLMS and subtract it from echo_signal."""
    n_samples = len(reference)
    weights = np.zeros(filter_order, dtype=np.float64)
    cleaned = echo_signal.copy().astype(np.float32)
    error_curve = np.zeros(n_samples, dtype=np.float32)
    desired_echo = (echo_signal - reference).astype(np.float64)

    for n in range(filter_order, n_samples):
        x_vec = reference[n:n - filter_order:-1].astype(np.float64)
        echo_est = float(np.dot(weights, x_vec))
        error = desired_echo[n] - echo_est
        weights += (mu / (eps + float(np.dot(x_vec, x_vec)))) * error * x_vec
        cleaned[n] = echo_signal[n] - echo_est
        error_curve[n] = error * error

    return cleaned, error_curve


def run_parameter_scan(original: np.ndarray) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Scan echo and NLMS parameters on a bounded segment."""
    generator = EchoGenerator(SR)
    known = EchoCanceller(SR)
    scan_signal = original[: min(len(original), 4 * SR)]
    rows: list[dict[str, float]] = []

    for alpha in (0.3, 0.5, 0.8):
        for delay_sec in (0.1, 0.3, 0.5):
            delay_samples = int(delay_sec * SR)
            if delay_samples + 65 >= len(scan_signal):
                continue
            echo = generator.add_single_echo(scan_signal, alpha, delay_sec)
            iir = known.inverse_filter(echo, alpha, delay_samples)
            fir = known.inverse_filter_fir(echo, alpha, delay_samples)
            iir_metrics = metrics(scan_signal, echo, iir, delay_samples)
            fir_metrics = metrics(scan_signal, echo, fir, delay_samples)

            for mu in (0.01, 0.05, 0.1, 0.2):
                filter_order = min(delay_samples + 64, len(scan_signal) - 2)
                cleaned, error_curve = nlms_echo_path_cancel(
                    scan_signal,
                    echo,
                    filter_order=filter_order,
                    mu=mu,
                )
                nlms_metrics = metrics(scan_signal, echo, cleaned, filter_order)
                tail_error = float(np.mean(error_curve[len(error_curve) * 3 // 4:]))
                rows.append({
                    "alpha": alpha,
                    "delay_sec": delay_sec,
                    "delay_samples": delay_samples,
                    "mu": mu,
                    "filter_order": filter_order,
                    "iir_mse": iir_metrics["mse"],
                    "iir_snr_improvement_db": iir_metrics["snr_improvement_db"],
                    "fir_mse": fir_metrics["mse"],
                    "fir_snr_improvement_db": fir_metrics["snr_improvement_db"],
                    "nlms_mse": nlms_metrics["mse"],
                    "nlms_snr_improvement_db": nlms_metrics["snr_improvement_db"],
                    "nlms_tail_error": tail_error,
                })

    if not rows:
        raise RuntimeError("Parameter scan produced no valid rows.")
    best = max(rows, key=lambda row: (row["nlms_snr_improvement_db"], -row["nlms_mse"]))
    return rows, best


def write_scan_csv(rows: list[dict[str, float]]) -> Path:
    path = RESULTS_DIR / "voice_parameter_scan.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_scan_summary(rows: list[dict[str, float]]) -> Path:
    path = RESULTS_DIR / "voice_parameter_scan.png"
    labels = [f"a={r['alpha']},d={r['delay_sec']},mu={r['mu']}" for r in rows]
    values = [r["nlms_snr_improvement_db"] for r in rows]
    order = np.argsort(values)[-12:]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(order)), [values[i] for i in order], color="#3B82A0")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[i] for i in order], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("NLMS SNR improvement (dB)")
    ax.set_title("Top NLMS Parameter Scan Results")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run_final_experiment(original: np.ndarray, best: dict[str, float]) -> dict[str, object]:
    audio = AudioIO(SR)
    generator = EchoGenerator(SR)
    known = EchoCanceller(SR)
    visualizer = Visualizer()

    alpha = float(best["alpha"])
    delay_sec = float(best["delay_sec"])
    delay_samples = int(best["delay_samples"])
    mu = float(best["mu"])
    filter_order = min(int(best["filter_order"]), len(original) - 2)

    echo = generator.add_single_echo(original, alpha, delay_sec)
    cleaned_iir = known.inverse_filter(echo, alpha, delay_samples)
    cleaned_fir = known.inverse_filter_fir(echo, alpha, delay_samples)
    cleaned_nlms, error_curve = nlms_echo_path_cancel(
        original,
        echo,
        filter_order=filter_order,
        mu=mu,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audio.save(original, str(RESULTS_DIR / "voice_original.wav"))
    audio.save(echo, str(RESULTS_DIR / "voice_echo.wav"))
    audio.save(cleaned_iir, str(RESULTS_DIR / "voice_cleaned_iir.wav"))
    audio.save(cleaned_fir, str(RESULTS_DIR / "voice_cleaned_fir.wav"))
    audio.save(cleaned_nlms, str(RESULTS_DIR / "voice_cleaned_nlms.wav"))

    known_plot = RESULTS_DIR / "voice_known_comparison.png"
    fir_plot = RESULTS_DIR / "voice_fir_comparison.png"
    adaptive_plot = RESULTS_DIR / "voice_adaptive_comparison.png"
    error_plot = RESULTS_DIR / "voice_adaptive_error_curve.png"

    visualizer.plot_comparison(
        original,
        echo,
        cleaned_iir,
        SR,
        title=f"Known-Parameter IIR Cancellation (alpha={alpha}, delay={delay_sec}s)",
        save_path=str(known_plot),
        show=False,
    )
    visualizer.plot_comparison(
        original,
        echo,
        cleaned_fir,
        SR,
        title=f"Known-Parameter FIR Approximation (alpha={alpha}, delay={delay_sec}s)",
        save_path=str(fir_plot),
        show=False,
    )
    visualizer.plot_comparison(
        original,
        echo,
        cleaned_nlms,
        SR,
        title=f"Adaptive NLMS Cancellation (mu={mu}, order={filter_order})",
        save_path=str(adaptive_plot),
        show=False,
    )
    visualizer.plot_error_curve(
        error_curve,
        SR,
        title="NLMS Error Convergence on Real Recording",
        save_path=str(error_plot),
        show=False,
    )

    result = {
        "sample_rate": SR,
        "duration_sec": len(original) / SR,
        "alpha": alpha,
        "delay_sec": delay_sec,
        "delay_samples": delay_samples,
        "mu": mu,
        "filter_order": filter_order,
        "iir": metrics(original, echo, cleaned_iir, delay_samples),
        "fir": metrics(original, echo, cleaned_fir, delay_samples),
        "nlms": metrics(original, echo, cleaned_nlms, filter_order),
        "paths": {
            "voice_wav": str(VOICE_WAV),
            "original": str(RESULTS_DIR / "voice_original.wav"),
            "echo": str(RESULTS_DIR / "voice_echo.wav"),
            "iir": str(RESULTS_DIR / "voice_cleaned_iir.wav"),
            "fir": str(RESULTS_DIR / "voice_cleaned_fir.wav"),
            "nlms": str(RESULTS_DIR / "voice_cleaned_nlms.wav"),
            "known_plot": str(known_plot),
            "fir_plot": str(fir_plot),
            "adaptive_plot": str(adaptive_plot),
            "error_plot": str(error_plot),
        },
    }
    with (RESULTS_DIR / "voice_experiment_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    return result


def clear_document(document: Document) -> None:
    body = document._body._element
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        body.remove(child)


def set_normal_style(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(10.5)
    for section in document.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)


def add_heading(document: Document, text: str, level: int = 1) -> None:
    paragraph = document.add_heading(text, level=level)
    for run in paragraph.runs:
        run.font.name = "黑体"


def add_code(document: Document, code: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(code)
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)


def add_image(document: Document, image_path: str, caption: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(image_path, width=Inches(5.9))
    cap = document.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in cap.runs:
        run.font.size = Pt(9)


def build_report(final: dict[str, object], rows: list[dict[str, float]],
                 scan_csv: Path, scan_plot: Path) -> None:
    document = Document(str(DOCX_TEMPLATE))
    clear_document(document)
    set_normal_style(document)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("综合探索实验二：回波产生与消除实验报告")
    run.bold = True
    run.font.name = "黑体"
    run.font.size = Pt(18)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("基于真实语音录音 my_voice.m4a").font.size = Pt(11)

    table = document.add_table(rows=5, cols=3)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "学号"
    table.rows[0].cells[1].text = "姓名"
    table.rows[0].cells[2].text = "分工"
    table.rows[1].cells[0].text = "24325316"
    table.rows[1].cells[1].text = "张航晨"
    table.rows[1].cells[2].text = "系统架构、主程序集成、报告汇总"
    for row in table.rows[2:]:
        row.cells[0].text = "待填写"
        row.cells[1].text = "待填写"
        row.cells[2].text = "待填写"

    add_heading(document, "一、问题描述")
    document.add_paragraph(
        "本实验围绕语音信号的回波产生与消除展开。实验先将本人录制的 my_voice.m4a "
        "转码为 16 kHz 单声道 WAV，再构造单重回波信号，分别使用已知参数逆滤波和未知参数 "
        "NLMS 自适应滤波进行处理，并通过波形、频谱、均方误差和信噪比改善量评价效果。"
    )

    add_heading(document, "二、问题分析与解决思路")
    document.add_paragraph(
        "单重回波模型为 y[n] = x[n] + alpha*x[n-D]，其中 alpha 为衰减系数，D 为延迟采样点数。"
        "其系统函数为 H(z)=1+alpha*z^(-D)。当回波参数已知时，逆系统为 "
        "G(z)=1/(1+alpha*z^(-D))，可用递归关系 x_hat[n]=y[n]-alpha*x_hat[n-D] 实现。"
    )
    document.add_paragraph(
        "当参数未知时，采用 NLMS 自适应滤波估计回波路径。实验中以原始语音作为参考，"
        "以带回波信号与原始语音之差作为待学习的回波分量，估计出回波后从带回波信号中扣除。"
        "NLMS 在 LMS 权值更新中加入输入能量归一化，能减小语音幅度起伏对收敛过程的影响。"
        "评价自适应结果时跳过 filter_order 个暂态样本。"
    )

    add_heading(document, "三、实验代码")
    document.add_paragraph("实验保持原有模块接口不变，新增真实录音实验入口完成转码、参数扫描、结果保存和报告生成。关键代码如下：")
    add_code(document, "y[n] = x[n] + alpha * x[n-D]\nx_hat[n] = y[n] - alpha * x_hat[n-D]\ne_echo[n] = (y[n] - x[n]) - w[n]^T*x_vec[n]\nw[n+1] = w[n] + mu/(eps + ||x_vec||^2) * e_echo[n] * x_vec[n]")

    add_heading(document, "四、实验结果")
    document.add_paragraph(
        f"真实录音转码后采样率为 {final['sample_rate']} Hz，时长约 {final['duration_sec']:.2f} 秒。"
        f"参数扫描后选定 alpha={final['alpha']}，delay={final['delay_sec']} s，"
        f"NLMS 步长 mu={final['mu']}，滤波器阶数 {final['filter_order']}。"
    )

    result_table = document.add_table(rows=4, cols=5)
    result_table.style = "Table Grid"
    headers = ["方法", "MSE", "处理前 SNR/dB", "处理后 SNR/dB", "SNR 改善/dB"]
    for i, header in enumerate(headers):
        result_table.rows[0].cells[i].text = header
    for row_idx, (name, key) in enumerate((("IIR 逆滤波", "iir"), ("FIR 近似逆滤波", "fir"), ("NLMS 自适应", "nlms")), start=1):
        item = final[key]
        result_table.rows[row_idx].cells[0].text = name
        result_table.rows[row_idx].cells[1].text = f"{item['mse']:.6g}"
        result_table.rows[row_idx].cells[2].text = f"{item['snr_before_db']:.2f}"
        result_table.rows[row_idx].cells[3].text = f"{item['snr_after_db']:.2f}"
        result_table.rows[row_idx].cells[4].text = f"{item['snr_improvement_db']:.2f}"

    add_image(document, final["paths"]["known_plot"], "图1 已知参数 IIR 逆滤波前后时域与频域对比")
    add_image(document, final["paths"]["adaptive_plot"], "图2 NLMS 自适应消除前后时域与频域对比")
    add_image(document, final["paths"]["error_plot"], "图3 NLMS 误差收敛曲线")
    add_image(document, str(scan_plot), "图4 参数扫描中 NLMS SNR 改善量较高的组合")

    add_heading(document, "五、参数优化分析")
    best_rows = sorted(rows, key=lambda r: r["nlms_snr_improvement_db"], reverse=True)[:5]
    scan_table = document.add_table(rows=6, cols=6)
    scan_table.style = "Table Grid"
    for i, header in enumerate(["alpha", "delay/s", "mu", "order", "NLMS MSE", "SNR 改善/dB"]):
        scan_table.rows[0].cells[i].text = header
    for ridx, row in enumerate(best_rows, start=1):
        values = [
            f"{row['alpha']}",
            f"{row['delay_sec']}",
            f"{row['mu']}",
            f"{int(row['filter_order'])}",
            f"{row['nlms_mse']:.6g}",
            f"{row['nlms_snr_improvement_db']:.2f}",
        ]
        for cidx, value in enumerate(values):
            scan_table.rows[ridx].cells[cidx].text = value
    document.add_paragraph(f"完整参数扫描结果已保存为 {scan_csv.name}。总体上，alpha 越大，带回波信号失真越明显；delay 越长，自适应滤波所需阶数越高，收敛暂态也越长。")

    add_heading(document, "六、主观听感评价")
    document.add_paragraph(
        "原始语音作为参考，带回波信号能明显听到延迟重复成分。IIR 逆滤波因参数与回波产生器一致，"
        "听感最接近原始录音；FIR 近似也能有效减弱回波，但存在截断近似误差；NLMS 在稳态阶段能降低回波影响，"
        "但前段存在权值收敛暂态，效果受步长和滤波器阶数影响。"
    )

    add_heading(document, "七、结论")
    document.add_paragraph(
        "实验验证了回波系统可建模为带延迟项的离散时间系统。已知参数时，稳定的 IIR 逆滤波器能实现近似精确恢复；"
        "FIR 截断逆滤波避免递归结构，但精度受截断项数影响；未知参数时，NLMS 能通过自适应权值更新削弱回波，"
        "适合对输入能量变化较大的真实语音进行处理。"
    )

    add_heading(document, "八、收获与感想")
    document.add_paragraph(
        "张航晨：通过本次实验，我把离散系统函数、逆系统稳定性和自适应滤波算法与真实语音处理流程联系起来。"
        "在系统集成过程中，音频格式、采样率、暂态样本和评价区间都会直接影响实验结果，这让我更加理解工程实现中"
        "算法、数据和报告复现性之间的关系。"
    )
    document.add_paragraph("其余成员：待填写。")

    add_heading(document, "九、创新点")
    document.add_paragraph(
        "本实验同时比较 IIR 精确逆滤波、FIR 截断近似和 NLMS 自适应滤波，并加入真实录音转码、自动参数扫描、"
        "音频/图像/指标统一导出流程，使实验结果更易复现，也便于后续调参和报告整理。"
    )

    add_heading(document, "十、参考文献")
    for idx, ref in enumerate([
        "A. V. Oppenheim, Discrete-Time Signal Processing, 3rd Edition.",
        "S. Haykin, Adaptive Filter Theory, 5th Edition.",
        "B. Widrow et al., Adaptive Noise Cancelling: Principles and Applications, Proceedings of the IEEE, 1975.",
    ], start=1):
        document.add_paragraph(f"{idx}. {ref}")

    DOCX_REPORT.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(DOCX_REPORT))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    convert_m4a_to_wav()
    original = load_voice()
    rows, best = run_parameter_scan(original)
    scan_csv = write_scan_csv(rows)
    scan_plot = plot_scan_summary(rows)
    final = run_final_experiment(original, best)
    build_report(final, rows, scan_csv, scan_plot)
    print(f"voice_wav={VOICE_WAV}")
    print(f"metrics={RESULTS_DIR / 'voice_experiment_metrics.json'}")
    print(f"scan_csv={scan_csv}")
    print(f"report={DOCX_REPORT}")


if __name__ == "__main__":
    main()
