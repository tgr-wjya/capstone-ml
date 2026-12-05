from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluate import (
    _compute_attack_breakdown,
    _metric_delta,
    _predict_onnx_batched,
    compute_metrics,
)
from src.features import FeatureExtractor, canonicalize_request
from src.rest_adapt_gen import assert_no_leakage


def _evaluate_group(
    artifact_dir: Path,
    model_names: tuple[str, ...],
    off_texts: list[str],
    y_off: np.ndarray,
    rest_texts: list[str],
    y_rest: np.ndarray,
    rest_attack_types: list[str],
) -> dict[str, Any]:
    extractor = FeatureExtractor.load_spec(artifact_dir / "feature_spec.json")
    manifest = json.loads((artifact_dir / "model_manifest.json").read_text(encoding="utf-8"))

    x_off = extractor.transform(off_texts)
    x_rest = extractor.transform(rest_texts)

    results: dict[str, Any] = {}
    for name in model_names:
        entry = manifest["models"][name]
        tau = float(entry["calibrated_threshold_fpr_1pct"])
        onnx_path = artifact_dir / "models" / f"{name}.onnx"

        off_probs = _predict_onnx_batched(onnx_path, x_off)
        rest_probs = _predict_onnx_batched(onnx_path, x_rest)

        results[name] = {
            "calibrated_threshold": tau,
            "offline_test": compute_metrics(y_off, off_probs, threshold=tau),
            "rest_eval": compute_metrics(y_rest, rest_probs, threshold=tau),
            "rest_by_attack_type": _compute_attack_breakdown(
                y_rest, rest_probs, rest_attack_types, tau
            ),
        }
    return results


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Domain Adaptation Before vs. After Report",
        "",
        f"- Offline test rows: {report['offline_test_rows']}",
        f"- Held-out REST eval rows: {report['rest_eval_rows']}",
        f"- Zero-leakage check: {report['leakage_verified']}",
        "",
        "## 1. Before vs. After on Held-Out REST JSON (`rest_api_eval.jsonl`)",
        "",
        "| Family | Stage | Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for base_name, adap_name in (("rf", "rf_adapted"), ("xgb", "xgb_adapted"), ("mlp", "mlp_adapted")):
        b = report["baseline"][base_name]
        a = report["adapted"][adap_name]
        for stage, m_name, d in (("Before", base_name.upper(), b), ("After", adap_name.upper(), a)):
            m = d["rest_eval"]
            lines.append(
                f"| {base_name.upper()} | {stage} | {m_name} | {d['calibrated_threshold']:.6f} | "
                f"{m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['fpr']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Delta Improvement on REST Eval (After minus Before)",
            "",
            "| Family | d_Accuracy | d_Precision | d_Recall | d_F1 | d_ROC_AUC | d_FPR |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for base_name in ("rf", "xgb", "mlp"):
        d = report["rest_delta"][base_name]
        lines.append(
            f"| {base_name.upper()} | {d['accuracy']:+.4f} | {d['precision']:+.4f} | "
            f"{d['recall']:+.4f} | {d['f1']:+.4f} | {d['roc_auc']:+.4f} | {d['fpr']:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. REST Breakdown by Traffic Class (Before vs. After)",
            "",
            "| Model | Normal FPR | SQLi Recall | XSS Recall |",
            "|---|---:|---:|---:|",
        ]
    )
    for group_key, names in (("baseline", ("rf", "xgb", "mlp")), ("adapted", ("rf_adapted", "xgb_adapted", "mlp_adapted"))):
        for name in names:
            bd = report[group_key][name]["rest_by_attack_type"]
            norm = bd.get("normal", {})
            sqli = bd.get("sqli", {})
            xss = bd.get("xss", {})
            lines.append(
                f"| {name.upper()} | "
                f"{norm.get('fpr_calibrated', 0.0):.4f} ({norm.get('fp_calibrated', 0)}/{norm.get('count', 0)}) | "
                f"{sqli.get('recall_calibrated', 0.0):.4f} ({sqli.get('tp_calibrated', 0)}/{sqli.get('count', 0)}) | "
                f"{xss.get('recall_calibrated', 0.0):.4f} ({xss.get('tp_calibrated', 0)}/{xss.get('count', 0)}) |"
            )

    lines.extend(
        [
            "",
            "## 4. Offline Legacy Test Retention (Before vs. After)",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group_key, names in (("baseline", ("rf", "xgb", "mlp")), ("adapted", ("rf_adapted", "xgb_adapted", "mlp_adapted"))):
        for name in names:
            m = report[group_key][name]["offline_test"]
            lines.append(
                f"| {name.upper()} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
                f"{m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['fpr']:.4f} |"
            )

    return "\n".join(lines) + "\n"


def evaluate_before_after(
    baseline_dir: Path,
    adapted_dir: Path,
    test_parquet: Path,
    rest_eval_jsonl: Path,
    out_dir: Path,
    rest_adapt_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare baseline and domain-adapted ONNX models on offline test and REST eval."""
    test_df = pd.read_parquet(test_parquet)
    off_texts = test_df["canonical_text"].astype(str).tolist()
    y_off = test_df["label"].to_numpy(dtype=np.int64)

    rest_rows = [
        json.loads(line)
        for line in rest_eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rest_texts = [
        canonicalize_request(r["method"], r["path"], r["query_string"], r["body"])
        for r in rest_rows
    ]
    y_rest = np.asarray([int(r["label"]) for r in rest_rows], dtype=np.int64)
    rest_attack_types = [str(r.get("attack_type", "")) for r in rest_rows]

    leakage_verified = False
    if rest_adapt_dir is not None:
        adapt_train = [
            json.loads(line)
            for line in (rest_adapt_dir / "rest_adapt_train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        adapt_val = [
            json.loads(line)
            for line in (rest_adapt_dir / "rest_adapt_val.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        forbidden = set(off_texts) | set(rest_texts)
        assert_no_leakage(adapt_train, adapt_val, forbidden)
        leakage_verified = True

    baseline = _evaluate_group(
        baseline_dir,
        ("rf", "xgb", "mlp"),
        off_texts,
        y_off,
        rest_texts,
        y_rest,
        rest_attack_types,
    )
    adapted = _evaluate_group(
        adapted_dir,
        ("rf_adapted", "xgb_adapted", "mlp_adapted"),
        off_texts,
        y_off,
        rest_texts,
        y_rest,
        rest_attack_types,
    )

    rest_delta = {
        base: _metric_delta(adapted[f"{base}_adapted"]["rest_eval"], baseline[base]["rest_eval"])
        for base in ("rf", "xgb", "mlp")
    }

    report: dict[str, Any] = {
        "offline_test_rows": int(len(y_off)),
        "rest_eval_rows": int(len(y_rest)),
        "leakage_verified": leakage_verified,
        "baseline": baseline,
        "adapted": adapted,
        "rest_delta": rest_delta,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "adaptation_report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    evaluate_before_after(
        Path("artifacts"),
        Path("artifacts/adapted"),
        Path("data/processed/test.parquet"),
        Path("data/rest_eval/rest_api_eval.jsonl"),
        Path("artifacts/reports"),
        rest_adapt_dir=Path("data/rest_adapt"),
    )
    print("Wrote artifacts/reports/adaptation_report.{json,md}")


if __name__ == "__main__":
    main()
