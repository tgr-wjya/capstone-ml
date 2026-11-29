from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import FeatureExtractor, canonicalize_request


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    """Compute binary classification metrics and confusion counts."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    preds = (y_p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_t, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_t, preds)), 5),
        "precision": round(float(precision_score(y_t, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y_t, preds, zero_division=0)), 5),
        "f1": round(float(f1_score(y_t, preds, zero_division=0)), 5),
        "roc_auc": round(auc, 5),
        "fpr": round(fpr, 5),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _predict_onnx_batched(
    onnx_path: Path, x_csr: csr_matrix, batch_size: int = 2048
) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs_chunks: list[np.ndarray] = []
    n = x_csr.shape[0]
    for start in range(0, n, batch_size):
        batch = x_csr[start : start + batch_size].toarray().astype(np.float32)
        out = sess.run(None, {"features": batch})
        probs_chunks.append(np.asarray(out[1], dtype=np.float32)[:, 1])
    return np.concatenate(probs_chunks) if probs_chunks else np.zeros(0, dtype=np.float32)


def _metric_delta(rest_m: dict, off_m: dict) -> dict[str, float]:
    keys = ("accuracy", "precision", "recall", "f1", "roc_auc", "fpr")
    return {k: round(float(rest_m[k]) - float(off_m[k]), 5) for k in keys}


def _render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Capstone ML Evaluation & Degradation Report", ""]
    ds = report.get("dataset_summary")
    if ds:
        srbh = ds.get("srbh2020", {})
        uni = ds.get("unified", {})
        splits = uni.get("splits", {})
        lines.extend(
            [
                "## 0. Dataset & Class Imbalance Summary",
                "",
                f"- CSIC 2010 raw rows: {ds.get('csic2010_raw_rows', 0)}",
                f"- SR-BH 2020 raw rows: {srbh.get('raw_rows', 0)} (kept {srbh.get('kept_rows', 0)}, dropped non-SQLi/XSS {srbh.get('dropped_non_sqli_xss', 0)})",
                f"- Unified deduplicated rows: {uni.get('deduplicated_total', 0)}",
                "",
                "| Split | Total | Normal (0) | Attack (1) | Normal/Attack Ratio |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for split_name in ("train", "val", "test"):
            sp = splits.get(split_name)
            if sp:
                lines.append(
                    f"| {split_name} | {sp['total']} | {sp['normal']} | {sp['attack']} | {sp['imbalance_ratio_neg_per_pos']} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 1. Offline Test vs. Cross-Domain REST JSON Degradation",
            "",
            "| Model | Threshold Mode | Split | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model_name, data in report["models"].items():
        for mode_label, key in (("default (0.5)", "default_05"), (f"calibrated ({data['calibrated_threshold']})", "calibrated")):
            for split_name in ("offline_test", "rest_eval"):
                m = data[split_name][key]
                lines.append(
                    f"| {model_name.upper()} | {mode_label} | {split_name} | "
                    f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                    f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['fpr']:.4f} |"
                )

    lines.extend(
        [
            "",
            "## 2. Delta Degradation (REST Eval minus Offline Test)",
            "",
            "| Model | Threshold Mode | d_Accuracy | d_Precision | d_Recall | d_F1 | d_ROC_AUC | d_FPR |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model_name, data in report["models"].items():
        for mode_label, key in (("default (0.5)", "default_05"), (f"calibrated ({data['calibrated_threshold']})", "calibrated")):
            d = data["degradation_delta"][key]
            lines.append(
                f"| {model_name.upper()} | {mode_label} | "
                f"{d['accuracy']:+.4f} | {d['precision']:+.4f} | {d['recall']:+.4f} | "
                f"{d['f1']:+.4f} | {d['roc_auc']:+.4f} | {d['fpr']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Class Imbalance Validation Ablation (Leak-Free Validation Split)",
            "",
            "| Model | Val Unweighted F1 (0.5) | Val Balanced F1 (0.5) | Val Calibrated F1 | Val Calibrated FPR |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model_name, data in report["models"].items():
        lines.append(
            f"| {model_name.upper()} | "
            f"{data['val_unweighted_05']['f1']:.4f} | "
            f"{data['val_balanced_05']['f1']:.4f} | "
            f"{data['val_balanced_calibrated']['f1']:.4f} | "
            f"{data['val_balanced_calibrated']['fpr']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_all(
    processed_dir: Path, rest_eval_path: Path, artifacts_dir: Path
) -> dict[str, Any]:
    extractor = FeatureExtractor.load_spec(artifacts_dir / "feature_spec.json")
    manifest = json.loads((artifacts_dir / "model_manifest.json").read_text(encoding="utf-8"))

    test_df = pd.read_parquet(processed_dir / "test.parquet")
    x_test = extractor.transform(test_df["canonical_text"].tolist())
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    rest_rows = [
        json.loads(line)
        for line in rest_eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rest_texts = [
        canonicalize_request(r["method"], r["path"], r["query_string"], r["body"])
        for r in rest_rows
    ]
    x_rest = extractor.transform(rest_texts)
    y_rest = np.array([int(r["label"]) for r in rest_rows], dtype=np.int64)

    dataset_stats_path = processed_dir / "dataset_stats.json"
    dataset_summary = (
        json.loads(dataset_stats_path.read_text(encoding="utf-8"))
        if dataset_stats_path.exists()
        else None
    )

    report: dict[str, Any] = {
        "offline_test_rows": int(len(y_test)),
        "rest_eval_rows": int(len(y_rest)),
        "dataset_summary": dataset_summary,
        "models": {},
    }

    for model_name, m_info in manifest["models"].items():
        onnx_path = Path(m_info["onnx_path"])
        tau = float(m_info["calibrated_threshold_fpr_1pct"])

        off_probs = _predict_onnx_batched(onnx_path, x_test)
        rest_probs = _predict_onnx_batched(onnx_path, x_rest)

        off_def = compute_metrics(y_test, off_probs, threshold=0.5)
        off_cal = compute_metrics(y_test, off_probs, threshold=tau)
        rest_def = compute_metrics(y_rest, rest_probs, threshold=0.5)
        rest_cal = compute_metrics(y_rest, rest_probs, threshold=tau)

        report["models"][model_name] = {
            "calibrated_threshold": tau,
            "val_unweighted_05": m_info["val_unweighted_05"],
            "val_balanced_05": m_info["val_balanced_05"],
            "val_balanced_calibrated": m_info["val_balanced_calibrated"],
            "offline_test": {"default_05": off_def, "calibrated": off_cal},
            "rest_eval": {"default_05": rest_def, "calibrated": rest_cal},
            "degradation_delta": {
                "default_05": _metric_delta(rest_def, off_def),
                "calibrated": _metric_delta(rest_cal, off_cal),
            },
        }

    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "evaluation_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    report = evaluate_all(
        Path("data/processed"),
        Path("data/rest_eval/rest_api_eval.jsonl"),
        Path("artifacts"),
    )
    print(Path("artifacts/reports/evaluation_report.md").read_text(encoding="utf-8"))
    del report


if __name__ == "__main__":
    main()
