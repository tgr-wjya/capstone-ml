from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.train_export import (
    calibrate_threshold,
    export_to_onnx,
    oversample_minority,
    verify_onnx_parity,
)


def test_oversample_minority_balances_1_to_1() -> None:
    x = csr_matrix(np.eye(10, 1008, dtype=np.float32))
    y = np.array([0] * 8 + [1] * 2)
    x_bal, y_bal = oversample_minority(x, y, seed=42)
    assert x_bal.shape[0] == 16
    assert int((y_bal == 0).sum()) == 8
    assert int((y_bal == 1).sum()) == 8


def test_calibrate_threshold_respects_max_fpr() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.6, 0.8, 0.7, 0.85, 0.95])
    tau = calibrate_threshold(y_true, y_prob, max_fpr=0.10)
    fpr = float(((y_prob >= tau) & (y_true == 0)).sum() / (y_true == 0).sum())
    assert fpr <= 0.10


def test_all_three_models_export_to_onnx_with_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x_dense = rng.normal(size=(60, 1008)).astype(np.float32)
    y = (x_dense[:, 0] > 0).astype(np.int64)
    x_csr = csr_matrix(x_dense)

    models = {
        "rf": RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42).fit(x_csr, y),
        "xgb": XGBClassifier(n_estimators=10, max_depth=3, eval_metric="logloss", random_state=42).fit(x_csr, y),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("mlp", MLPClassifier(hidden_layer_sizes=(16,), max_iter=20, random_state=42)),
            ]
        ).fit(x_csr, y),
    }

    for name, est in models.items():
        onnx_path = tmp_path / f"{name}.onnx"
        export_to_onnx(name, est, 1008, onnx_path)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].name == "features"
        diff = verify_onnx_parity(est, onnx_path, x_dense[:10], tol=1e-4)
        assert diff < 1e-4


def test_xgb_onnx_parity_on_zero_heavy_sparse_like_input(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x_dense = np.zeros((120, 1008), dtype=np.float32)
    x_dense[:, 0] = rng.uniform(0, 1, size=120).astype(np.float32)
    x_dense[:, 1000] = rng.uniform(0, 5, size=120).astype(np.float32)
    y = (x_dense[:, 0] > 0.5).astype(np.int64)

    est = XGBClassifier(
        n_estimators=20,
        max_depth=4,
        tree_method="hist",
        eval_metric="logloss",
        random_state=42,
    ).fit(x_dense, y)

    onnx_path = tmp_path / "xgb_sparse_like.onnx"
    export_to_onnx("xgb", est, 1008, onnx_path)
    diff = verify_onnx_parity(est, onnx_path, x_dense[:30], tol=1e-4)
    assert diff < 1e-4

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs = np.asarray(sess.run(None, {"features": x_dense[:30]})[1], dtype=np.float32)[:, 1]
    assert float(probs.max() - probs.min()) > 0.2

