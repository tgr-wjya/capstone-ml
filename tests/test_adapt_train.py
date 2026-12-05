import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.adapt_train import calibrate_dual_threshold, run_adaptation_pipeline


def test_calibrate_dual_threshold_enforces_fpr_on_both_slices() -> None:
    y_leg = np.array([0] * 500 + [1] * 500)
    p_leg = np.array([0.20] * 500 + [0.85] * 500)
    y_rest = np.array([0] * 25 + [1] * 25)
    p_rest = np.array([0.65] * 25 + [0.90] * 25)

    tau = calibrate_dual_threshold(y_leg, p_leg, y_rest, p_rest, max_fpr=0.02)
    assert tau >= 0.70
    assert tau <= 0.85


def test_run_adaptation_pipeline_exports_three_onnx_models(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    rest = tmp_path / "rest_adapt"
    out = tmp_path / "adapted"
    proc.mkdir()
    rest.mkdir()

    leg_rows = []
    for i in range(60):
        q = f"user=alice{i}&page={i}"
        leg_rows.append({"canonical_text": q, "label": 0, "source": "srbh2020"})
        atk = f"id={i}' OR 1=1--" if i % 2 == 0 else f"q=<script>alert({i})</script>"
        leg_rows.append({"canonical_text": atk, "label": 1, "source": "srbh2020"})

    pd.DataFrame(leg_rows[:80]).to_parquet(proc / "train.parquet", index=False)
    pd.DataFrame(leg_rows[80:]).to_parquet(proc / "val.parquet", index=False)

    rest_train = []
    rest_val = []
    for i in range(40):
        b_ok = json.dumps({"account": {"id": i, "bio": "backend engineer"}})
        b_bad = json.dumps(
            {
                "ticket": {
                    "note": f"<script>alert({i})</script>" if i % 2 == 0 else f"' UNION SELECT {i}--"
                }
            }
        )
        target = rest_train if i < 28 else rest_val
        target.append({"method": "POST", "path": "/v2/a", "query_string": "", "body": b_ok, "label": 0})
        target.append({"method": "POST", "path": "/v2/b", "query_string": "", "body": b_bad, "label": 1})

    (rest / "rest_adapt_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rest_train) + "\n", encoding="utf-8"
    )
    (rest / "rest_adapt_val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rest_val) + "\n", encoding="utf-8"
    )

    manifest = run_adaptation_pipeline(proc, rest, out, rest_repeat=2)
    assert (out / "feature_spec.json").exists()
    assert (out / "model_manifest.json").exists()
    for name in ("rf_adapted", "xgb_adapted", "mlp_adapted"):
        assert name in manifest["models"]
        assert (out / "models" / f"{name}.onnx").exists()
        assert manifest["models"][name]["onnx_parity_max_diff"] < 1e-4
