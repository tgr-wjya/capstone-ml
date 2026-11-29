from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as CommonFloatTensorType
from scipy.sparse import csr_matrix
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features import TOTAL_FEATURES, FeatureExtractor


def oversample_minority(
    x: csr_matrix, y: np.ndarray, seed: int = 42
) -> tuple[csr_matrix, np.ndarray]:
    """Deterministically oversample minority class 1:1 on sparse CSR matrix."""
    y_arr = np.asarray(y, dtype=np.int64)
    idx0 = np.where(y_arr == 0)[0]
    idx1 = np.where(y_arr == 1)[0]
    if len(idx0) == 0 or len(idx1) == 0 or len(idx0) == len(idx1):
        return x, y_arr

    rng = np.random.default_rng(seed)
    if len(idx0) > len(idx1):
        maj_idx, min_idx = idx0, idx1
    else:
        maj_idx, min_idx = idx1, idx0

    extra = rng.choice(min_idx, size=len(maj_idx) - len(min_idx), replace=True)
    combined = np.concatenate([maj_idx, min_idx, extra])
    rng.shuffle(combined)
    return x[combined], y_arr[combined]


def calibrate_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01
) -> float:
    """Pick probability threshold maximizing TPR/F1 subject to FPR <= max_fpr."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    fprs, tprs, thresholds = roc_curve(y_t, y_p)

    best_tau = 0.99
    best_score = (-1.0, -1.0)
    for fpr, tpr, tau in zip(fprs, tprs, thresholds):
        if not np.isfinite(tau) or tau <= 0.0 or tau > 1.0:
            continue
        actual_fpr = float(((y_p >= tau) & (y_t == 0)).sum() / max((y_t == 0).sum(), 1))
        if actual_fpr <= max_fpr:
            f1 = float(f1_score(y_t, (y_p >= tau).astype(np.int64), zero_division=0))
            candidate = (float(tpr), f1)
            if candidate > best_score:
                best_score = candidate
                best_tau = float(tau)
    return round(best_tau, 6)


def export_to_onnx(
    model_name: str, estimator: Any, n_features: int, out_path: Path
) -> None:
    """Export sklearn RF/MLP or XGBClassifier to opset-15 ONNX with zipmap=False."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if model_name == "xgb":
        onx = convert_xgboost(
            estimator,
            initial_types=[("features", CommonFloatTensorType([None, n_features]))],
            target_opset=15,
        )
    else:
        target_step = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
        onx = convert_sklearn(
            estimator,
            initial_types=[("features", SklFloatTensorType([None, n_features]))],
            target_opset=15,
            options={id(target_step): {"zipmap": False}},
        )
    out_path.write_bytes(onx.SerializeToString())


def verify_onnx_parity(
    estimator: Any, onnx_path: Path, x_sample: np.ndarray, tol: float = 1e-4
) -> float:
    """Compare native Python predict_proba[:, 1] against onnxruntime output."""
    x_f32 = np.asarray(x_sample, dtype=np.float32)
    native_probs = np.asarray(estimator.predict_proba(x_f32), dtype=np.float32)[:, 1]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = sess.run(None, {"features": x_f32})
    if not isinstance(outputs[1], np.ndarray):
        raise TypeError(f"Expected float32 ndarray probabilities (zipmap=False), got {type(outputs[1])}")
    ort_probs = np.asarray(outputs[1], dtype=np.float32)[:, 1]
    max_diff = float(np.max(np.abs(native_probs - ort_probs)))
    if max_diff >= tol:
        raise AssertionError(f"ONNX parity diff {max_diff:.6f} >= {tol}")
    return max_diff


def _val_summary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    preds = (y_prob >= threshold).astype(np.int64)
    n_neg = max(int((y_true == 0).sum()), 1)
    fpr = float(((preds == 1) & (y_true == 0)).sum() / n_neg)
    return {
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "fpr": round(fpr, 5),
    }


def run_training_pipeline(processed_dir: Path, artifacts_dir: Path) -> dict:
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    extractor = FeatureExtractor(max_features=1000).fit(train_df["canonical_text"].tolist())
    spec_path = artifacts_dir / "feature_spec.json"
    extractor.save_spec(spec_path)
    print("[stage] transforming train/val to sparse float32 CSR...", flush=True)
    x_train = extractor.transform(train_df["canonical_text"].tolist())
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    x_val = extractor.transform(val_df["canonical_text"].tolist())
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    print(f"[stage] shapes: x_train={x_train.shape}, x_val={x_val.shape}", flush=True)

    n_neg = int((y_train == 0).sum())
    n_pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = n_neg / n_pos

    x_train_bal, y_train_bal = oversample_minority(x_train, y_train, seed=42)

    configs: dict[str, dict[str, Any]] = {
        "rf": {
            "unweighted": RandomForestClassifier(
                n_estimators=60,
                max_depth=16,
                max_samples=0.3,
                random_state=42,
                n_jobs=4,
            ),
            "balanced": RandomForestClassifier(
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
        "xgb": {
            "unweighted": XGBClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                eval_metric="logloss",
                random_state=42,
                n_jobs=4,
            ),
            "balanced": XGBClassifier(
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
        "mlp": {
            "unweighted": Pipeline(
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
            "balanced": Pipeline(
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

    models_dir = artifacts_dir / "models"
    manifest: dict[str, Any] = {
        "n_features": TOTAL_FEATURES,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "models": {},
    }

    val_sample_dense = x_val[:200].toarray().astype(np.float32)

    for name, cfg in configs.items():
        t0 = time.perf_counter()
        use_dense = name == "xgb"
        fit_x_unw = x_train.toarray().astype(np.float32) if use_dense else x_train
        if use_dense:
            fit_x_bal = (
                fit_x_unw
                if cfg["fit_x"] is x_train
                else cfg["fit_x"].toarray().astype(np.float32)
            )
        else:
            fit_x_bal = cfg["fit_x"]
        eval_x_val = x_val.toarray().astype(np.float32) if use_dense else x_val

        unw = cfg["unweighted"].fit(fit_x_unw, y_train)
        unw_val_prob = unw.predict_proba(eval_x_val)[:, 1]
        unw_summary = _val_summary(y_val, unw_val_prob, threshold=0.5)

        bal = cfg["balanced"].fit(fit_x_bal, cfg["fit_y"])
        bal_val_prob = bal.predict_proba(eval_x_val)[:, 1]
        tau = calibrate_threshold(y_val, bal_val_prob, max_fpr=0.01)
        bal_default = _val_summary(y_val, bal_val_prob, threshold=0.5)
        bal_cal = _val_summary(y_val, bal_val_prob, threshold=tau)

        onnx_path = models_dir / f"{name}.onnx"
        export_to_onnx(name, bal, TOTAL_FEATURES, onnx_path)
        parity_diff = verify_onnx_parity(bal, onnx_path, val_sample_dense, tol=1e-4)
        elapsed = round(time.perf_counter() - t0, 2)

        if use_dense:
            del fit_x_unw, fit_x_bal, eval_x_val
            gc.collect()

        manifest["models"][name] = {
            "onnx_path": str(onnx_path.as_posix()),
            "onnx_size_bytes": onnx_path.stat().st_size,
            "onnx_parity_max_diff": round(parity_diff, 8),
            "calibrated_threshold_fpr_1pct": tau,
            "train_seconds": elapsed,
            "val_unweighted_05": unw_summary,
            "val_balanced_05": bal_default,
            "val_balanced_calibrated": bal_cal,
        }
        print(
            f"[trained] {name}: tau={tau}, val_cal={bal_cal}, onnx_diff={parity_diff:.2e}, {elapsed}s",
            flush=True,
        )

    manifest_path = artifacts_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    run_training_pipeline(Path("data/processed"), Path("artifacts"))


if __name__ == "__main__":
    main()
