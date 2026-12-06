import json
from pathlib import Path

import numpy as np

from src.evaluate import (
    _compute_attack_breakdown,
    _compute_source_breakdown,
    _render_markdown,
    compute_metrics,
    evaluate_all,
)
from src.rest_eval_gen import generate_rest_eval_dataset


def test_generate_rest_eval_balanced_valid_json() -> None:
    rows = generate_rest_eval_dataset(n_benign=50, n_attack=50, seed=42)
    assert len(rows) == 100
    assert sum(r["label"] == 0 for r in rows) == 50
    assert sum(r["label"] == 1 for r in rows) == 50
    for r in rows:
        if r["body"]:
            json.loads(r["body"])


def test_compute_metrics_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0
    assert m["roc_auc"] == 1.0


def test_render_markdown_includes_dataset_summary() -> None:
    sample_report = {
        "offline_test_rows": 100,
        "rest_eval_rows": 50,
        "dataset_summary": {
            "csic2010_raw_rows": 97065,
            "srbh2020": {"raw_rows": 907815, "kept_rows": 775511, "dropped_non_sqli_xss": 132304},
            "unified": {
                "deduplicated_total": 253187,
                "splits": {
                    "train": {"total": 177230, "normal": 57204, "attack": 120026, "imbalance_ratio_neg_per_pos": 0.477},
                    "val": {"total": 37978, "normal": 12258, "attack": 25720, "imbalance_ratio_neg_per_pos": 0.477},
                    "test": {"total": 37979, "normal": 12258, "attack": 25721, "imbalance_ratio_neg_per_pos": 0.477},
                },
            },
        },
        "models": {},
    }
    md = _render_markdown(sample_report)
    assert "Dataset & Class Imbalance Summary" in md
    assert "253187" in md
    assert "132304" in md
    assert Path("src/evaluate.py").exists()
    assert callable(evaluate_all)


def test_source_and_attack_breakdowns() -> None:
    y_test = np.array([0, 1, 0, 1])
    probs = np.array([0.1, 0.9, 0.8, 0.2])
    sources = np.array(["csic2010", "csic2010", "srbh2020", "srbh2020"])
    src_out = _compute_source_breakdown(y_test, probs, sources, tau=0.5)
    assert src_out["csic2010"]["calibrated"]["accuracy"] == 1.0
    assert src_out["srbh2020"]["calibrated"]["accuracy"] == 0.0

    y_rest = np.array([0, 1, 1])
    p_rest = np.array([0.9, 0.8, 0.2])
    atk_types = ["normal", "sqli", "xss"]
    atk_out = _compute_attack_breakdown(y_rest, p_rest, atk_types, tau=0.5)
    assert atk_out["normal"]["fpr_calibrated"] == 1.0
    assert atk_out["sqli"]["recall_calibrated"] == 1.0
    assert atk_out["xss"]["recall_calibrated"] == 0.0
