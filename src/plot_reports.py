from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_MODELS = ("rf", "xgb", "mlp")
_MODEL_LABELS = {"rf": "Random Forest", "xgb": "XGBoost", "mlp": "MLP (Baseline)"}
_PALETTE = ("#1f4e79", "#d95f02", "#2b8cbe", "#7570b3")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _annotate_bars(ax: plt.Axes, bars: Any, fmt: str = "{:.3f}", fontsize: int = 8) -> None:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def plot_imbalance_ablation(eval_report: dict[str, Any], out_dir: Path) -> Path:
    """Plot validation F1 and FPR across unweighted, balanced, and calibrated modes."""
    labels = [_MODEL_LABELS[m] for m in _MODELS]
    x = np.arange(len(labels))
    width = 0.25

    modes = (
        ("Unweighted (t=0.5)", "val_unweighted_05", _PALETTE[0]),
        ("Balanced (t=0.5)", "val_balanced_05", _PALETTE[1]),
        ("Balanced + Calibrated", "val_balanced_calibrated", _PALETTE[2]),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    for idx, (label, key, color) in enumerate(modes):
        f1_vals = [eval_report["models"][m][key]["f1"] for m in _MODELS]
        fpr_vals = [eval_report["models"][m][key]["fpr"] * 100.0 for m in _MODELS]
        offset = (idx - 1) * width
        b1 = ax1.bar(x + offset, f1_vals, width, label=label, color=color)
        b2 = ax2.bar(x + offset, fpr_vals, width, label=label, color=color)
        _annotate_bars(ax1, b1, "{:.3f}", fontsize=7.5)
        _annotate_bars(ax2, b2, "{:.2f}%", fontsize=7.5)

    ax1.set_title("Skor F1 Validasi (Penanganan Ketimpangan Data)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.92, 1.01)
    ax1.set_ylabel("F1-Score")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.set_title("False Positive Rate Validasi (Target <= 1,00%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.0, 4.3)
    ax2.set_ylabel("FPR (%)")
    ax2.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.1, label="Batas Target 1,00%")
    ax2.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "fig1_imbalance_ablation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cross_domain_degradation(eval_report: dict[str, Any], out_dir: Path) -> Path:
    """Plot offline_test vs. rest_eval calibrated metrics per model."""
    metrics = (
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-Score"),
        ("fpr", "FPR"),
    )
    x = np.arange(len(metrics))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=300, sharey=True)
    for ax, model in zip(axes, _MODELS):
        m_data = eval_report["models"][model]
        off_vals = [m_data["offline_test"]["calibrated"][k] for k, _ in metrics]
        rest_vals = [m_data["rest_eval"]["calibrated"][k] for k, _ in metrics]
        b1 = ax.bar(x - width / 2, off_vals, width, label="Offline Test (CSIC+SR-BH)", color=_PALETTE[0])
        b2 = ax.bar(x + width / 2, rest_vals, width, label="REST JSON Eval", color=_PALETTE[1])
        _annotate_bars(ax, b1, "{:.2f}", fontsize=7)
        _annotate_bars(ax, b2, "{:.2f}", fontsize=7)
        ax.set_title(f"{_MODEL_LABELS[model]}\n(tau = {m_data['calibrated_threshold']})")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.15)

    axes[0].set_ylabel("Nilai Metrik (0 - 1)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Degradasi Performa Lintas-Domain: Offline Test vs. REST JSON (Calibrated)", fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "fig2_cross_domain_degradation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices(eval_report: dict[str, Any], out_dir: Path) -> Path:
    """Plot 2x3 calibrated confusion matrices comparing offline_test and rest_eval."""
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), dpi=300)
    splits = (("offline_test", "Offline Test (n=37.979)"), ("rest_eval", "REST JSON Eval (n=500)"))

    for row_idx, (split_key, split_title) in enumerate(splits):
        for col_idx, model in enumerate(_MODELS):
            ax = axes[row_idx, col_idx]
            m = eval_report["models"][model][split_key]["calibrated"]
            matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.float64)
            row_sums = matrix.sum(axis=1, keepdims=True)
            pct = np.divide(matrix, np.maximum(row_sums, 1.0)) * 100.0

            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Normal", "Pred Serangan"], fontsize=8.5)
            ax.set_yticklabels(["Aktual Normal", "Aktual Serangan"], fontsize=8.5)
            ax.set_title(f"{_MODEL_LABELS[model]} - {split_title}", fontsize=9.5)
            ax.grid(False)

            for i in range(2):
                for j in range(2):
                    val = int(matrix[i, j])
                    p_val = pct[i, j]
                    txt_color = "white" if p_val > 55 else "#111111"
                    ax.text(
                        j,
                        i,
                        f"{val:,}\n({p_val:.1f}%)",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=9,
                        fontweight="bold",
                    )

    fig.suptitle("Matriks Konfusi (Threshold Terkalibrasi): Lonjakan False Positive pada REST JSON", fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "fig3_confusion_matrices.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_latency_and_memory(
    node_report: dict[str, Any], bun_report: dict[str, Any] | None, out_dir: Path
) -> Path:
    """Plot Node.js vs. Bun CPU latency percentiles and p50 extract/infer split."""
    node_map = {b["model"]: b for b in node_report["benchmarks"]}
    bun_map = {b["model"]: b for b in bun_report["benchmarks"]} if bun_report else {}

    labels = [_MODEL_LABELS[m] for m in _MODELS]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    if bun_map:
        width = 0.13
        series = (
            ("Node p50", [node_map[m]["total_p50_ms"] for m in _MODELS], "#1f4e79"),
            ("Node p95", [node_map[m]["total_p95_ms"] for m in _MODELS], "#4a7ebb"),
            ("Node p99", [node_map[m]["total_p99_ms"] for m in _MODELS], "#8fb4e3"),
            ("Bun p50", [bun_map[m]["total_p50_ms"] for m in _MODELS], "#d95f02"),
            ("Bun p95", [bun_map[m]["total_p95_ms"] for m in _MODELS], "#f38b3c"),
            ("Bun p99", [bun_map[m]["total_p99_ms"] for m in _MODELS], "#f9be8f"),
        )
        for idx, (lbl, vals, col) in enumerate(series):
            offset = (idx - 2.5) * width
            bars = ax1.bar(x + offset, vals, width, label=lbl, color=col)
            _annotate_bars(ax1, bars, "{:.2f}", fontsize=6.5)
        ax1.set_title("Distribusi Latensi In-Process CPU (Node.js v24 vs. Bun v1.4)")
    else:
        width = 0.25
        series = (
            ("p50", [node_map[m]["total_p50_ms"] for m in _MODELS], _PALETTE[0]),
            ("p95", [node_map[m]["total_p95_ms"] for m in _MODELS], _PALETTE[2]),
            ("p99", [node_map[m]["total_p99_ms"] for m in _MODELS], _PALETTE[1]),
        )
        for idx, (lbl, vals, col) in enumerate(series):
            offset = (idx - 1) * width
            bars = ax1.bar(x + offset, vals, width, label=lbl, color=col)
            _annotate_bars(ax1, bars, "{:.2f}", fontsize=7.5)
        ax1.set_title(f"Distribusi Latensi In-Process CPU ({node_report['runtime']})")

    ax1.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.1, label="Batas 1,00 ms")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latensi per Request (ms)")
    ax1.set_ylim(0.0, 2.2)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5)

    # Panel 2: Stacked p50 extract vs infer (Node and Bun side-by-side)
    w2 = 0.34 if bun_map else 0.45
    n_ext = np.array([node_map[m]["extract_p50_ms"] for m in _MODELS])
    n_inf = np.array([node_map[m]["infer_p50_ms"] for m in _MODELS])
    if bun_map:
        b_ext = np.array([bun_map[m]["extract_p50_ms"] for m in _MODELS])
        b_inf = np.array([bun_map[m]["infer_p50_ms"] for m in _MODELS])
        ax2.bar(x - w2 / 2, n_ext, w2, label="Node: Ekstraksi Fitur", color="#1f4e79")
        ax2.bar(x - w2 / 2, n_inf, w2, bottom=n_ext, label="Node: Inferensi ONNX", color="#6baed6")
        ax2.bar(x + w2 / 2, b_ext, w2, label="Bun: Ekstraksi Fitur", color="#d95f02")
        ax2.bar(x + w2 / 2, b_inf, w2, bottom=b_ext, label="Bun: Inferensi ONNX", color="#fdae6b")
        for i in range(len(labels)):
            ax2.text(x[i] - w2 / 2, n_ext[i] + n_inf[i] + 0.01, f"{n_ext[i]+n_inf[i]:.3f}", ha="center", fontsize=7.5)
            ax2.text(x[i] + w2 / 2, b_ext[i] + b_inf[i] + 0.01, f"{b_ext[i]+b_inf[i]:.3f}", ha="center", fontsize=7.5)
    else:
        ax2.bar(x, n_ext, w2, label="Ekstraksi Fitur", color="#1f4e79")
        ax2.bar(x, n_inf, w2, bottom=n_ext, label="Inferensi ONNX", color="#6baed6")
        for i in range(len(labels)):
            ax2.text(x[i], n_ext[i] + n_inf[i] + 0.01, f"{n_ext[i]+n_inf[i]:.3f}", ha="center", fontsize=8)

    ax2.set_title("Komposisi Latensi p50 (Ekstraksi + Inferensi ONNX)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Latensi p50 (ms)")
    ax2.set_ylim(0.0, 0.58)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.2)

    fig.tight_layout()
    out_path = out_dir / "fig4_latency_and_memory.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_benign_feature_shift(eval_report: dict[str, Any], out_dir: Path) -> Path:
    """Plot relative shift ratio (REST JSON benign mean / Offline benign mean)."""
    shift = eval_report["benign_feature_shift"]
    off_b = shift["offline_benign"]
    rest_b = shift["rest_benign"]

    features = [
        ("sql_kw_count", "SQL Keyword Count"),
        ("special_char_ratio", "Special Char Ratio"),
        ("total_length", "Total Length"),
        ("max_token_length", "Max Token Length"),
        ("kw_density", "Keyword Density"),
        ("shannon_entropy", "Shannon Entropy"),
        ("digit_ratio", "Digit Ratio"),
    ]
    ratios = [rest_b[k]["mean"] / max(off_b[k]["mean"], 1e-9) for k, _ in features]
    labels = [lbl for _, lbl in features]
    y = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=300)
    colors = ["#c0392b" if r >= 1.5 else ("#2b8cbe" if r >= 1.0 else "#7f8c8d") for r in ratios]
    bars = ax.barh(y, ratios, color=colors)
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=1.0, label="Baseline Offline = 1,0x")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Rasio Rata-Rata Fitur (REST JSON Normal / Offline Test Normal)")
    ax.set_title("Pergeseran Distribusi Fitur Leksikal pada Request Normal (Penyebab Lonjakan FPR)")
    ax.set_xlim(0.0, max(ratios) * 1.24)

    for bar, r, (k, _) in zip(bars, ratios, features):
        x_pos = max(r, 1.03) + 0.12 if 0.7 <= r < 1.0 else r + 0.12
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r:.2f}x ({off_b[k]['mean']:.3f} -> {rest_b[k]['mean']:.3f})",
            va="center",
            fontsize=8.5,
        )

    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    out_path = out_dir / "fig5_benign_feature_shift.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(reports_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate all evaluation and latency charts into artifacts/figures/."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    eval_report = json.loads((reports_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    node_report = json.loads((reports_dir / "latency_report.json").read_text(encoding="utf-8"))
    bun_path = reports_dir / "latency_report_bun.json"
    bun_report = json.loads(bun_path.read_text(encoding="utf-8")) if bun_path.exists() else None

    outputs = [
        plot_imbalance_ablation(eval_report, figures_dir),
        plot_cross_domain_degradation(eval_report, figures_dir),
        plot_confusion_matrices(eval_report, figures_dir),
        plot_latency_and_memory(node_report, bun_report, figures_dir),
        plot_benign_feature_shift(eval_report, figures_dir),
    ]
    return outputs


def main() -> None:
    paths = generate_all_figures(Path("artifacts/reports"), Path("artifacts/figures"))
    for p in paths:
        print(f"[figure] {p.as_posix()}")


if __name__ == "__main__":
    main()
