import json

import numpy as np

from src.evaluate import compute_metrics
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
