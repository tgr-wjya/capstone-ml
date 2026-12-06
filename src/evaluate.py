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

from src.features import DENSE_DIM, FeatureExtractor, canonicalize_request, compute_dense_features

_DENSE_FEATURE_NAMES = (
    "shannon_entropy",
    "total_length",
    "max_token_length",
    "digit_ratio",
    "special_char_ratio",
    "sql_kw_count",
    "xss_kw_count",
    "kw_density",
)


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


def _compute_source_breakdown(
    y_test: np.ndarray,
    off_probs: np.ndarray,
    sources: np.ndarray | None,
    tau: float,
) -> dict[str, Any]:
    """Evaluate offline test metrics per dataset source (e.g., csic2010 vs. srbh2020)."""
    if sources is None:
        return {}
    out: dict[str, Any] = {}
    for src in sorted({str(s) for s in sources}):
        mask = sources == src
        if not np.any(mask):
            continue
        out[src] = {
            "count": int(mask.sum()),
            "default_05": compute_metrics(y_test[mask], off_probs[mask], threshold=0.5),
            "calibrated": compute_metrics(y_test[mask], off_probs[mask], threshold=tau),
        }
    return out


def _compute_attack_breakdown(
    y_rest: np.ndarray,
    rest_probs: np.ndarray,
    attack_types: list[str],
    tau: float,
) -> dict[str, Any]:
    """Break down REST eval performance by attack_type (normal FPR, sqli/xss recall)."""
    types_arr = np.array(attack_types)
    out: dict[str, Any] = {}
    for label_type in sorted({t for t in attack_types if t}):
        mask = types_arr == label_type
        y_sub = y_rest[mask]
        p_sub = rest_probs[mask]
        count = int(mask.sum())
        pred_def = (p_sub >= 0.5).astype(np.int64)
        pred_cal = (p_sub >= tau).astype(np.int64)
        if label_type == "normal" or int((y_sub == 0).sum()) == count:
            fp_def = int((pred_def == 1).sum())
            fp_cal = int((pred_cal == 1).sum())
            out[label_type] = {
                "count": count,
                "fp_default": fp_def,
                "fpr_default": round(fp_def / max(count, 1), 5),
                "fp_calibrated": fp_cal,
                "fpr_calibrated": round(fp_cal / max(count, 1), 5),
            }
        else:
            tp_def = int((pred_def == 1).sum())
            tp_cal = int((pred_cal == 1).sum())
            out[label_type] = {
                "count": count,
                "tp_default": tp_def,
                "recall_default": round(tp_def / max(count, 1), 5),
                "tp_calibrated": tp_cal,
                "recall_calibrated": round(tp_cal / max(count, 1), 5),
            }
    return out


def _summarize_dense_matrix(mat: np.ndarray) -> dict[str, dict[str, float]]:
    if len(mat) == 0:
        return {}
    summary: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(_DENSE_FEATURE_NAMES):
        col = mat[:, idx]
        summary[name] = {
            "mean": round(float(np.mean(col)), 5),
            "median": round(float(np.median(col)), 5),
            "p95": round(float(np.percentile(col, 95)), 5),
        }
    return summary


def _compute_benign_feature_shift(
    extractor: FeatureExtractor,
    off_benign_texts: list[str],
    rest_benign_texts: list[str],
) -> dict[str, Any]:
    """Compare dense lexical feature distributions on benign offline vs. REST JSON requests."""
    off_mat = (
        np.vstack([compute_dense_features(t, extractor._sql_regex, extractor._xss_regex) for t in off_benign_texts])
        if off_benign_texts
        else np.zeros((0, DENSE_DIM), dtype=np.float32)
    )
    rest_mat = (
        np.vstack([compute_dense_features(t, extractor._sql_regex, extractor._xss_regex) for t in rest_benign_texts])
        if rest_benign_texts
        else np.zeros((0, DENSE_DIM), dtype=np.float32)
    )
    return {
        "offline_benign_count": int(len(off_benign_texts)),
        "rest_benign_count": int(len(rest_benign_texts)),
        "offline_benign": _summarize_dense_matrix(off_mat),
        "rest_benign": _summarize_dense_matrix(rest_mat),
    }


def _collect_rest_fp_examples(
    extractor: FeatureExtractor,
    rest_rows: list[dict[str, Any]],
    rest_texts: list[str],
    y_rest: np.ndarray,
    rest_probs: np.ndarray,
    tau: float,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Collect highest-confidence benign REST JSON requests falsely blocked at threshold tau."""
    candidates: list[tuple[float, int]] = []
    for idx, (y_val, prob) in enumerate(zip(y_rest.tolist(), rest_probs.tolist())):
        if y_val == 0 and prob >= tau:
            candidates.append((float(prob), idx))
    candidates.sort(key=lambda item: item[0], reverse=True)

    examples: list[dict[str, Any]] = []
    for prob, idx in candidates[:limit]:
        row = rest_rows[idx]
        text = rest_texts[idx]
        dense = compute_dense_features(text, extractor._sql_regex, extractor._xss_regex)
        examples.append(
            {
                "method": row.get("method", ""),
                "path": row.get("path", ""),
                "prob": round(prob, 5),
                "canonical_preview": text[:180],
                "dense_features": {
                    name: round(float(dense[i]), 5) for i, name in enumerate(_DENSE_FEATURE_NAMES)
                },
            }
        )
    return examples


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

    if any("offline_by_source" in d for d in report["models"].values()):
        lines.extend(
            [
                "",
                "## 4. Offline Test Breakdown by Source (Calibrated Threshold)",
                "",
                "| Model | Source | Rows | Accuracy | Precision | Recall | F1 | FPR |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name, data in report["models"].items():
            for src, src_data in data.get("offline_by_source", {}).items():
                m = src_data["calibrated"]
                lines.append(
                    f"| {model_name.upper()} | {src} | {src_data['count']} | "
                    f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                    f"{m['f1']:.4f} | {m['fpr']:.4f} |"
                )

    if any("rest_by_attack_type" in d for d in report["models"].values()):
        lines.extend(
            [
                "",
                "## 5. REST Eval Breakdown by Traffic Class (Calibrated Threshold)",
                "",
                "| Model | Normal FPR (FP/250) | SQLi Recall (TP/SQLi) | XSS Recall (TP/XSS) |",
                "|---|---:|---:|---:|",
            ]
        )
        for model_name, data in report["models"].items():
            atk = data.get("rest_by_attack_type", {})
            norm = atk.get("normal", {})
            sqli = atk.get("sqli", {})
            xss = atk.get("xss", {})
            lines.append(
                f"| {model_name.upper()} | "
                f"{norm.get('fpr_calibrated', 0.0):.4f} ({norm.get('fp_calibrated', 0)}/{norm.get('count', 0)}) | "
                f"{sqli.get('recall_calibrated', 0.0):.4f} ({sqli.get('tp_calibrated', 0)}/{sqli.get('count', 0)}) | "
                f"{xss.get('recall_calibrated', 0.0):.4f} ({xss.get('tp_calibrated', 0)}/{xss.get('count', 0)}) |"
            )

    shift = report.get("benign_feature_shift")
    if shift and shift.get("offline_benign") and shift.get("rest_benign"):
        lines.extend(
            [
                "",
                "## 6. Benign Feature Distribution Shift (Offline Test vs. REST JSON)",
                "",
                "| Feature | Offline Mean (Median) | REST JSON Mean (Median) | Offline p95 | REST JSON p95 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for feat_name in _DENSE_FEATURE_NAMES:
            off_s = shift["offline_benign"][feat_name]
            rest_s = shift["rest_benign"][feat_name]
            lines.append(
                f"| {feat_name} | {off_s['mean']:.4f} ({off_s['median']:.4f}) | "
                f"{rest_s['mean']:.4f} ({rest_s['median']:.4f}) | "
                f"{off_s['p95']:.4f} | {rest_s['p95']:.4f} |"
            )

    if any("offline_test" in d for d in report["models"].values()):
        lines.extend(
            [
                "",
                "## 7. Confusion Matrix Counts (Calibrated Threshold)",
                "",
                "| Model | Split | TP | FP | TN | FN |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for model_name, data in report["models"].items():
            for split_name in ("offline_test", "rest_eval"):
                m = data[split_name]["calibrated"]
                lines.append(
                    f"| {model_name.upper()} | {split_name} | {m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} |"
                )

    lines.append("")
    return "\n".join(lines)


def evaluate_all(
    processed_dir: Path, rest_eval_path: Path, artifacts_dir: Path
) -> dict[str, Any]:
    extractor = FeatureExtractor.load_spec(artifacts_dir / "feature_spec.json")
    manifest = json.loads((artifacts_dir / "model_manifest.json").read_text(encoding="utf-8"))

    test_df = pd.read_parquet(processed_dir / "test.parquet")
    off_texts = test_df["canonical_text"].tolist()
    x_test = extractor.transform(off_texts)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    off_sources = test_df["source"].to_numpy() if "source" in test_df.columns else None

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
    rest_attack_types = [
        str(r.get("attack_type") or ("normal" if int(r["label"]) == 0 else "attack"))
        for r in rest_rows
    ]

    dataset_stats_path = processed_dir / "dataset_stats.json"
    dataset_summary = (
        json.loads(dataset_stats_path.read_text(encoding="utf-8"))
        if dataset_stats_path.exists()
        else None
    )

    off_benign_texts = [t for t, y in zip(off_texts, y_test.tolist()) if y == 0]
    rest_benign_texts = [t for t, y in zip(rest_texts, y_rest.tolist()) if y == 0]

    report: dict[str, Any] = {
        "offline_test_rows": int(len(y_test)),
        "rest_eval_rows": int(len(y_rest)),
        "dataset_summary": dataset_summary,
        "benign_feature_shift": _compute_benign_feature_shift(
            extractor, off_benign_texts, rest_benign_texts
        ),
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
            "offline_by_source": _compute_source_breakdown(y_test, off_probs, off_sources, tau),
            "rest_by_attack_type": _compute_attack_breakdown(
                y_rest, rest_probs, rest_attack_types, tau
            ),
            "rest_fp_examples": _collect_rest_fp_examples(
                extractor, rest_rows, rest_texts, y_rest, rest_probs, tau, limit=5
            ),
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
