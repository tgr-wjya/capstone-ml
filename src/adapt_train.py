from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import TOTAL_FEATURES, FeatureExtractor, canonicalize_request
from src.train_export import (
    _val_summary,
    export_to_onnx,
    oversample_minority,
    verify_onnx_parity,
)


def _slice_rates(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> tuple[float, float, float]:
    preds = y_prob >= tau
    n_neg = max(int((y_true == 0).sum()), 1)
    n_pos = max(int((y_true == 1).sum()), 1)
    fpr = float(((preds) & (y_true == 0)).sum() / n_neg)
    tpr = float(((preds) & (y_true == 1)).sum() / n_pos)
    f1 = float(f1_score(y_true, preds.astype(np.int64), zero_division=0))
    return fpr, tpr, f1


def calibrate_dual_threshold(
    y_leg: np.ndarray,
    p_leg: np.ndarray,
    y_rest: np.ndarray,
    p_rest: np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """Pick probability threshold satisfying FPR <= max_fpr on both legacy and REST val slices."""
    y_l = np.asarray(y_leg, dtype=np.int64)
    p_l = np.asarray(p_leg, dtype=np.float64)
    y_r = np.asarray(y_rest, dtype=np.int64)
    p_r = np.asarray(p_rest, dtype=np.float64)

    grid = np.concatenate(
        [
            np.quantile(p_l, np.linspace(0.0, 1.0, 200)) if len(p_l) > 0 else np.array([]),
            np.unique(p_r),
            np.array([0.5, 0.99]),
        ]
    )
    candidates = np.unique(grid)
    candidates = candidates[np.isfinite(candidates) & (candidates > 0.0) & (candidates <= 1.0)]

    best_tau: float | None = None
    best_score = (-1.0, -1.0)

    fallback_tau = 0.99
    fallback_score = (float("inf"), -1.0)

    for tau in candidates:
        tau_f = float(tau)
        fpr_l, tpr_l, f1_l = _slice_rates(y_l, p_l, tau_f)
        fpr_r, tpr_r, f1_r = _slice_rates(y_r, p_r, tau_f)

        worst_fpr = max(fpr_l, fpr_r)
        min_tpr = min(tpr_l, tpr_r)
        mean_f1 = 0.5 * (f1_l + f1_r)

        if worst_fpr <= max_fpr:
            score = (min_tpr, mean_f1)
            if score > best_score:
                best_score = score
                best_tau = tau_f

        fb_key = (-worst_fpr, min_tpr)
        if fb_key > (-fallback_score[0], fallback_score[1]):
            fallback_score = (worst_fpr, min_tpr)
            fallback_tau = tau_f

    chosen = best_tau if best_tau is not None else fallback_tau
    return round(float(chosen), 6)


def _load_rest_jsonl(path: Path) -> tuple[list[str], np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        texts.append(canonicalize_request(row["method"], row["path"], row["query_string"], row["body"]))
        labels.append(int(row["label"]))
    return texts, np.asarray(labels, dtype=np.int64)


def run_adaptation_pipeline(
    processed_dir: Path,
    rest_adapt_dir: Path,
    artifacts_adapted_dir: Path,
    rest_repeat: int = 4,
) -> dict[str, Any]:
    """Train domain-adapted RF/XGB/MLP on legacy + repeated REST JSON and export ONNX."""
    if rest_repeat < 1:
        raise ValueError("rest_repeat must be >= 1")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    rest_train_texts, rest_train_y = _load_rest_jsonl(rest_adapt_dir / "rest_adapt_train.jsonl")
    rest_val_texts, y_val_rest = _load_rest_jsonl(rest_adapt_dir / "rest_adapt_val.jsonl")

    leg_train_texts = train_df["canonical_text"].astype(str).tolist()
    leg_train_y = train_df["label"].to_numpy(dtype=np.int64)

    combined_texts = leg_train_texts + (rest_train_texts * rest_repeat)
    combined_y = np.concatenate([leg_train_y, np.tile(rest_train_y, rest_repeat)])

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(combined_texts))
    shuffled_texts = [combined_texts[i] for i in perm]
    y_train = combined_y[perm]

    artifacts_adapted_dir.mkdir(parents=True, exist_ok=True)
    extractor = FeatureExtractor(max_features=1000).fit(shuffled_texts)
    spec_path = artifacts_adapted_dir / "feature_spec.json"
    extractor.save_spec(spec_path)

    x_train = extractor.transform(shuffled_texts)
    x_val_leg = extractor.transform(val_df["canonical_text"].astype(str).tolist())
    y_val_leg = val_df["label"].to_numpy(dtype=np.int64)
    x_val_rest = extractor.transform(rest_val_texts)

    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = n_neg / n_pos
    x_train_bal, y_train_bal = oversample_minority(x_train, y_train, seed=42)

    configs: dict[str, dict[str, Any]] = {
        "rf_adapted": {
            "base": "rf",
            "estimator": RandomForestClassifier(
                n_estimators=60,
                max_depth=16,
                max_samples=0.3,
                class_weight="balanced",
                random_state=42,
                n_jobs=4,
            ),
            "fit_x": x_train,
            "fit_y": y_train,
        },
        "xgb_adapted": {
            "base": "xgb",
            "estimator": XGBClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=4,
            ),
            "fit_x": x_train,
            "fit_y": y_train,
        },
        "mlp_adapted": {
            "base": "mlp",
            "estimator": Pipeline(
                [
                    ("scaler", StandardScaler(with_mean=False)),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            batch_size=512,
                            max_iter=20,
                            early_stopping=True,
                            n_iter_no_change=5,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "fit_x": x_train_bal,
            "fit_y": y_train_bal,
        },
    }

    models_dir = artifacts_adapted_dir / "models"
    manifest: dict[str, Any] = {
        "n_features": TOTAL_FEATURES,
        "train_rows": int(len(y_train)),
        "rest_train_rows": int(len(rest_train_y)),
        "rest_repeat": int(rest_repeat),
        "val_rows": int(len(y_val_leg)),
        "rest_val_rows": int(len(y_val_rest)),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "models": {},
    }

    val_sample_dense = x_val_leg[: min(200, x_val_leg.shape[0])].toarray().astype(np.float32)

    for name, cfg in configs.items():
        t0 = time.perf_counter()
        use_dense = cfg["base"] == "xgb"
        fit_x = cfg["fit_x"].toarray().astype(np.float32) if use_dense else cfg["fit_x"]
        eval_x_leg = x_val_leg.toarray().astype(np.float32) if use_dense else x_val_leg
        eval_x_rest = x_val_rest.toarray().astype(np.float32) if use_dense else x_val_rest

        est = cfg["estimator"].fit(fit_x, cfg["fit_y"])
        p_leg = est.predict_proba(eval_x_leg)[:, 1]
        p_rest = est.predict_proba(eval_x_rest)[:, 1]
        tau = calibrate_dual_threshold(y_val_leg, p_leg, y_val_rest, p_rest, max_fpr=0.01)

        onnx_path = models_dir / f"{name}.onnx"
        export_to_onnx(cfg["base"], est, TOTAL_FEATURES, onnx_path)
        parity_diff = verify_onnx_parity(est, onnx_path, val_sample_dense, tol=1e-4)
        elapsed = round(time.perf_counter() - t0, 2)

        if use_dense:
            del fit_x, eval_x_leg, eval_x_rest
            gc.collect()

        manifest["models"][name] = {
            "onnx_path": str(onnx_path.as_posix()),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnx_parity_max_diff": round(parity_diff, 8),
            "calibrated_threshold_fpr_1pct": tau,
            "train_seconds": elapsed,
            "val_balanced_calibrated": _val_summary(y_val_leg, p_leg, threshold=tau),
            "val_rest_calibrated": _val_summary(y_val_rest, p_rest, threshold=tau),
        }
        print(
            f"[adapted] {name}: tau={tau}, leg_val={manifest['models'][name]['val_balanced_calibrated']}, "
            f"rest_val={manifest['models'][name]['val_rest_calibrated']}, {elapsed}s",
            flush=True,
        )

    manifest_path = artifacts_adapted_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Train domain-adapted RF/XGB/MLP ONNX models.")
    parser.add_argument("--rest-repeat", type=int, default=4)
    args = parser.parse_args()
    run_adaptation_pipeline(
        Path("data/processed"),
        Path("data/rest_adapt"),
        Path("artifacts/adapted"),
        rest_repeat=args.rest_repeat,
    )


if __name__ == "__main__":
    main()
