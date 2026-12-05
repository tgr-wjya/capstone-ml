# Domain Adaptation & Dual-Model Middleware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a leak-free, diverse REST JSON adaptation corpus in `capstone-ml/`, train and dual-calibrate `rf_adapted`, `xgb_adapted`, and `mlp_adapted` ONNX models, produce a Before-vs.-After empirical evaluation report, and wire dual-profile serving into `capstone-middleware/` so baseline and adapted models can be compared live on one server.

**Architecture:** `capstone-ml/src/rest_adapt_gen.py` builds general multi-schema REST JSON train/val splits disjoint from `rest_api_eval.jsonl` and `test.parquet`. `capstone-ml/src/adapt_train.py` mixes `train.parquet` with repeated `rest_adapt_train`, refits a `1000`-dim char n-gram `FeatureExtractor`, calibrates thresholds against `FPR <= 0.01` on both legacy and REST val slices, and exports opset-15 `.onnx` models under `artifacts/adapted/`. `capstone-middleware/` maps each `ModelName` (`rf|xgb|mlp|rf_adapted|xgb_adapted|mlp_adapted`) to its own `(session, spec, threshold)` profile via a single `ModelName` registry in `src/config.ts`.

**Tech Stack:** Python 3.12 (`uv`), `scikit-learn`, `xgboost`, `skl2onnx`, `onnxmltools`, `onnxruntime`, `pytest`, Bun `1.4.4+`, TypeScript, `hono`, `onnxruntime-node`, `bun:test`.

**Spec:** `capstone-ml/docs/superpowers/specs/2026-12-05-domain-adaptation-design.md`

## Global Constraints

- Baseline artifacts in `capstone-ml/artifacts/` and `capstone-middleware/{models/{rf,xgb,mlp}.onnx,config/{feature_spec,model_manifest}.json}` remain untouched for Before-vs.-After comparison.
- Feature vector dimension remains strictly `1008` `float32` (`1000` L2-normalized char n-gram TF-IDF `n=2..4` + `8` dense lexical/entropy features); ONNX export uses opset 15, `zipmap=False`, input `"features"`, outputs `"label"` and `"probabilities"`.
- Zero `canonical_text` overlap is permitted between `(rest_adapt_train ∪ rest_adapt_val)` and either `data/rest_eval/rest_api_eval.jsonl` or `data/processed/test.parquet`.
- All `capstone-ml` training steps keep `float32` sparse CSR matrices and `n_jobs=4` (safe for 8 GB host memory).
- Parent academic `.docx`/`.pdf` deliverables in `Proposal Seminar/` are never tracked or modified.

## Review Focus

- Path-omission leakage trap: `canonicalize_request()` omits `path` whenever `query_string` or `body` is non-empty, so `rest_adapt_gen.py` must avoid overlapping `(query_string, body)` payloads too, not only endpoint names (pinned in Task 1).
- Legacy val drowning out REST val during calibration: `val.parquet` (`37,978` rows) is ~38x larger than `rest_adapt_val.jsonl` (`1,000` rows), so `calibrate_dual_threshold` must enforce `FPR <= max_fpr` on both slices independently (pinned in Task 2).
- `XGBClassifier` ONNX dispatch for `xgb_adapted`: `export_to_onnx` in `src/train_export.py` switches on `model_name == "xgb"`, so `adapt_train.py` must pass base type `"xgb"`/`"rf"`/`"mlp"` when exporting `*_adapted.onnx` (pinned in Task 2).
- Optional adapted artifacts at middleware startup: if `config/adapted/model_manifest.json` is absent while `defaultModel` is baseline (`xgb`), `createOnnxClassifier` must still start with the 3 baseline models, while failing fast if `defaultModel` explicitly selects an adapted model whose files are missing (pinned in Task 4).
- Single source of truth for `ModelName` validation: `ml-guard.ts`, `admin.ts`, and `replay.ts` must share `isModelName()` from `src/config.ts` instead of duplicating `["rf", "xgb", "mlp"]` sets (pinned in Task 5).

---

### Task 1: Disjoint REST JSON Adaptation Corpus (`capstone-ml/src/rest_adapt_gen.py`)

**Files:**
- Create: `capstone-ml/src/rest_adapt_gen.py`
- Test: `capstone-ml/tests/test_rest_adapt_gen.py`

**Interfaces:**
- Consumes: `canonicalize_request` (`src/features.py`), `data/rest_eval/rest_api_eval.jsonl`, `data/processed/test.parquet`.
- Produces:
  - `export` in Python: `load_extra_jsonl(path: Path) -> list[dict]`
  - `assert_no_leakage(train_rows: list[dict], val_rows: list[dict], forbidden_canonical_texts: set[str]) -> None`
  - `generate_rest_adapt_splits(n_train_benign: int = 2000, n_train_attack: int = 2000, n_val_benign: int = 500, n_val_attack: int = 500, seed: int = 1337, extra_jsonl: Path | None = None) -> tuple[list[dict], list[dict]]`

- [ ] **Step 1: Write the failing adaptation corpus & leakage test**

```python
# capstone-ml/tests/test_rest_adapt_gen.py
import json
from pathlib import Path

import pandas as pd
import pytest

from src.features import canonicalize_request
from src.rest_adapt_gen import assert_no_leakage, generate_rest_adapt_splits


def test_generate_rest_adapt_splits_disjoint_and_balanced(tmp_path: Path) -> None:
    extra = tmp_path / "extra.jsonl"
    extra.write_text(
        json.dumps(
            {
                "method": "POST",
                "path": "/v2/custom",
                "query_string": "",
                "body": json.dumps({"note": "extra benign ticket #1", "ok": True}),
                "label": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    train_rows, val_rows = generate_rest_adapt_splits(
        n_train_benign=200,
        n_train_attack=200,
        n_val_benign=50,
        n_val_attack=50,
        seed=1337,
        extra_jsonl=extra,
    )
    assert len(train_rows) >= 300
    assert len(val_rows) >= 80
    assert any(r["label"] == 0 for r in train_rows) and any(r["label"] == 1 for r in train_rows)
    assert any("<script>" in (r["body"] + r["query_string"]).lower() for r in train_rows)

    train_canon = {canonicalize_request(r["method"], r["path"], r["query_string"], r["body"]) for r in train_rows}
    val_canon = {canonicalize_request(r["method"], r["path"], r["query_string"], r["body"]) for r in val_rows}
    assert train_canon.isdisjoint(val_canon)

    rest_eval_path = Path("data/rest_eval/rest_api_eval.jsonl")
    forbidden = set()
    if rest_eval_path.exists():
        for line in rest_eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                forbidden.add(canonicalize_request(row["method"], row["path"], row["query_string"], row["body"]))
    test_pq = Path("data/processed/test.parquet")
    if test_pq.exists():
        df = pd.read_parquet(test_pq, columns=["canonical_text"])
        forbidden.update(df["canonical_text"].astype(str).tolist())

    assert_no_leakage(train_rows, val_rows, forbidden)


def test_assert_no_leakage_raises_on_overlap() -> None:
    row = {"method": "GET", "path": "/v2/x", "query_string": "k=hello", "body": "", "label": 0}
    with pytest.raises(AssertionError):
        assert_no_leakage([row], [], {"k=hello"})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_rest_adapt_gen.py -v` (from `capstone-ml/`)
Expected: FAIL with `ModuleNotFoundError: No module named 'src.rest_adapt_gen'`.

- [ ] **Step 3: Implement `capstone-ml/src/rest_adapt_gen.py`**

Implement diverse benign REST JSON templates (`/v2/accounts/profile`, `/v2/workspaces/settings`, `/v2/tickets`, `/v2/webhooks/dispatch`, `/v2/catalog/search`, `/v2/invoices`) using distinct keys (`account`, `workspace`, `ticket`, `webhook`, `catalog_filter`, `invoice_id`, `keyword=`, `expr=`, `term=`, `filter_val=`) and benign SQL/XSS-adjacent prose (`"Select the workspace tier and update alert threshold"`, `"Order #42 includes android webhook support"`). Include SQLi and XSS payloads across nested JSON, JSON arrays, URL-encoded bodies, JSON-escaped `\u003cscript\u003e`, and single/double-encoded queries (explicitly including `<script>alert(1)</script>` and variants). Deduplicate on `canonical_text` (partitioning train vs. val cleanly by `canonical_text` before sampling targets so `train_canon ∩ val_canon == ∅`), drop any row colliding with `forbidden_canonical_texts` if passed or fail in `assert_no_leakage`, and add CLI `main()` supporting `--extra-jsonl` writing `data/rest_adapt/rest_adapt_train.jsonl` and `data/rest_adapt/rest_adapt_val.jsonl`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_rest_adapt_gen.py -v`
Expected: 2 passing tests.

- [ ] **Step 5: Commit**

```bash
git add src/rest_adapt_gen.py tests/test_rest_adapt_gen.py
git commit -m "feat: add disjoint REST JSON adaptation corpus generator with leakage gate"
```

---

### Task 2: Domain-Adapted Training & Dual-Slice Calibration (`capstone-ml/src/adapt_train.py`)

**Files:**
- Create: `capstone-ml/src/adapt_train.py`
- Test: `capstone-ml/tests/test_adapt_train.py`

**Interfaces:**
- Consumes: `TOTAL_FEATURES`, `FeatureExtractor`, `canonicalize_request` (`src/features.py`), `oversample_minority`, `export_to_onnx`, `verify_onnx_parity`, `_val_summary` (`src/train_export.py`).
- Produces:
  - `calibrate_dual_threshold(y_leg: np.ndarray, p_leg: np.ndarray, y_rest: np.ndarray, p_rest: np.ndarray, max_fpr: float = 0.01) -> float`
  - `run_adaptation_pipeline(processed_dir: Path, rest_adapt_dir: Path, artifacts_adapted_dir: Path, rest_repeat: int = 4) -> dict`

- [ ] **Step 1: Write the failing dual-calibration and pipeline test**

```python
# capstone-ml/tests/test_adapt_train.py
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.adapt_train import calibrate_dual_threshold, run_adaptation_pipeline
from src.features import canonicalize_request


def test_calibrate_dual_threshold_enforces_fpr_on_both_slices() -> None:
    # Legacy slice (1000 rows) allows tau=0.30, but REST slice (50 rows) needs tau>=0.70 for FPR<=0.02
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
        b_bad = json.dumps({"ticket": {"note": f"<script>alert({i})</script>" if i % 2 == 0 else f"' UNION SELECT {i}--"}})
        target = rest_train if i < 28 else rest_val
        target.append({"method": "POST", "path": "/v2/a", "query_string": "", "body": b_ok, "label": 0})
        target.append({"method": "POST", "path": "/v2/b", "query_string": "", "body": b_bad, "label": 1})

    (rest / "rest_adapt_train.jsonl").write_text("\n".join(json.dumps(r) for r in rest_train) + "\n", encoding="utf-8")
    (rest / "rest_adapt_val.jsonl").write_text("\n".join(json.dumps(r) for r in rest_val) + "\n", encoding="utf-8")

    manifest = run_adaptation_pipeline(proc, rest, out, rest_repeat=2)
    assert (out / "feature_spec.json").exists()
    assert (out / "model_manifest.json").exists()
    for name in ("rf_adapted", "xgb_adapted", "mlp_adapted"):
        assert name in manifest["models"]
        assert (out / "models" / f"{name}.onnx").exists()
        assert manifest["models"][name]["onnx_parity_max_diff"] < 1e-4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_adapt_train.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.adapt_train'`.

- [ ] **Step 3: Implement `capstone-ml/src/adapt_train.py`**

- Implement `calibrate_dual_threshold`: build candidate threshold grid from `np.unique(np.concatenate([p_leg, p_rest, [0.5, 0.99]]))` (capped/sampled cleanly if >2000 unique scores by taking quantiles + exact REST unique scores so sweep stays sub-second), evaluate `fpr_leg`, `fpr_rest`, `tpr_leg`, `tpr_rest`, `mean_f1`, pick threshold maximizing `(min(tpr_leg, tpr_rest), mean_f1)` among candidates with `fpr_leg <= max_fpr and fpr_rest <= max_fpr` (fallback: minimum `max(fpr_leg, fpr_rest)`).
- Implement `run_adaptation_pipeline`:
  - Read `train.parquet`, `val.parquet`, `rest_adapt_train.jsonl`, `rest_adapt_val.jsonl`.
  - Repeat `rest_adapt_train` rows `rest_repeat` times (`>= 1`), combine with `train.parquet`, shuffle deterministically (`seed=42`).
  - Fit `FeatureExtractor(max_features=1000)` on combined training `canonical_text` and save to `artifacts_adapted_dir / "feature_spec.json"`.
  - Train balanced RF (`n_estimators=60, max_depth=16, max_samples=0.3, class_weight="balanced", n_jobs=4`), balanced XGB (`n_estimators=150, max_depth=6, learning_rate=0.1, tree_method="hist", scale_pos_weight=..., n_jobs=4`, dense `float32`), and balanced MLP (`oversample_minority` + `StandardScaler(with_mean=False)` + `MLPClassifier((128, 64), batch_size=512, max_iter=20, early_stopping=True)`).
  - Export each via `export_to_onnx(base_name, model, TOTAL_FEATURES, out_path)` where `base_name` is `"rf"`, `"xgb"`, or `"mlp"` (ensuring XGBoost routes to `convert_xgboost`), verify parity `< 1e-4`, compute `val_balanced_calibrated` and `val_rest_calibrated`, and write `artifacts_adapted_dir / "model_manifest.json"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_adapt_train.py -v`
Expected: 2 passing tests.

- [ ] **Step 5: Commit**

```bash
git add src/adapt_train.py tests/test_adapt_train.py
git commit -m "feat: add domain-adapted training and dual-slice calibration pipeline"
```

---

### Task 3: Before vs. After Evaluation Report & Full Adapted Run (`capstone-ml/src/evaluate_adapted.py`)

**Files:**
- Create: `capstone-ml/src/evaluate_adapted.py`
- Test: `capstone-ml/tests/test_evaluate_adapted.py`

**Interfaces:**
- Consumes: `FeatureExtractor`, `canonicalize_request` (`src/features.py`), `compute_metrics`, `_predict_onnx_batched`, `_compute_attack_breakdown` (`src/evaluate.py`).
- Produces:
  - `evaluate_before_after(baseline_dir: Path, adapted_dir: Path, test_parquet: Path, rest_eval_jsonl: Path, out_dir: Path, rest_adapt_dir: Path | None = None) -> dict`
  - Writes `out_dir / "adaptation_report.json"` and `out_dir / "adaptation_report.md"`.

- [ ] **Step 1: Write the failing Before-vs.-After report test**

```python
# capstone-ml/tests/test_evaluate_adapted.py
import json
from pathlib import Path

import pandas as pd

from src.adapt_train import run_adaptation_pipeline
from src.evaluate_adapted import evaluate_before_after
from src.train_export import run_training_pipeline


def test_evaluate_before_after_writes_comparison_report(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    rest_adapt = tmp_path / "rest_adapt"
    base_art = tmp_path / "artifacts"
    adap_art = tmp_path / "artifacts" / "adapted"
    reports = tmp_path / "reports"
    proc.mkdir()
    rest_adapt.mkdir()

    rows = []
    for i in range(50):
        rows.append({"canonical_text": f"page={i}&user=alice", "label": 0, "source": "srbh2020"})
        rows.append({"canonical_text": f"id={i}' OR 1=1--", "label": 1, "source": "srbh2020"})
    pd.DataFrame(rows[:60]).to_parquet(proc / "train.parquet", index=False)
    pd.DataFrame(rows[60:80]).to_parquet(proc / "val.parquet", index=False)
    pd.DataFrame(rows[80:]).to_parquet(proc / "test.parquet", index=False)

    rest_train = [
        {"method": "POST", "path": "/v2/a", "query_string": "", "body": json.dumps({"account": f"u{i}"}), "label": 0}
        for i in range(15)
    ] + [
        {"method": "POST", "path": "/v2/b", "query_string": "", "body": json.dumps({"ticket": f"' OR {i}={i}--"}), "label": 1}
        for i in range(15)
    ]
    rest_val = [
        {"method": "POST", "path": "/v2/a", "query_string": "", "body": json.dumps({"account": f"v{i}"}), "label": 0}
        for i in range(10)
    ] + [
        {"method": "POST", "path": "/v2/b", "query_string": "", "body": json.dumps({"ticket": f"<script>alert({i})</script>"}), "label": 1}
        for i in range(10)
    ]
    (rest_adapt / "rest_adapt_train.jsonl").write_text("\n".join(json.dumps(r) for r in rest_train) + "\n", encoding="utf-8")
    (rest_adapt / "rest_adapt_val.jsonl").write_text("\n".join(json.dumps(r) for r in rest_val) + "\n", encoding="utf-8")

    rest_eval_path = tmp_path / "rest_eval.jsonl"
    rest_eval_rows = [
        {"method": "POST", "path": "/api/v1/orders", "query_string": "", "body": json.dumps({"order_id": f"O-{i}"}), "label": 0, "attack_type": "normal"}
        for i in range(10)
    ] + [
        {"method": "POST", "path": "/api/v1/comments", "query_string": "", "body": json.dumps({"text": f"<script>alert({i})</script>"}), "label": 1, "attack_type": "xss"}
        for i in range(10)
    ]
    rest_eval_path.write_text("\n".join(json.dumps(r) for r in rest_eval_rows) + "\n", encoding="utf-8")

    run_training_pipeline(proc, base_art)
    run_adaptation_pipeline(proc, rest_adapt, adap_art, rest_repeat=2)
    report = evaluate_before_after(base_art, adap_art, proc / "test.parquet", rest_eval_path, reports, rest_adapt_dir=rest_adapt)

    assert "baseline" in report and "adapted" in report
    assert (reports / "adaptation_report.json").exists()
    md = (reports / "adaptation_report.md").read_text(encoding="utf-8")
    assert "Before vs. After" in md
    assert "XGB_ADAPTED" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evaluate_adapted.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluate_adapted'`.

- [ ] **Step 3: Implement `capstone-ml/src/evaluate_adapted.py` and run real adapted pipeline**

1. Implement `evaluate_before_after`: load baseline + adapted `feature_spec.json` and `model_manifest.json`, verify zero leakage against `rest_adapt_dir` when provided, run batched ONNX inference for all 3 baseline + 3 adapted models on `test.parquet` (`offline_test`) and `rest_api_eval.jsonl` (`rest_eval`), compute `compute_metrics` and `_compute_attack_breakdown`, compute Before-vs.-After deltas (`adapted - baseline`), and write `adaptation_report.json` + `adaptation_report.md`.
2. Run all tests (`uv run pytest -v`), then execute the real domain-adaptation pipeline on `capstone-ml/`:
   - `uv run python -m src.rest_adapt_gen`
   - `uv run python -m src.adapt_train`
   - `uv run python -m src.evaluate_adapted`
   Verify `artifacts/reports/adaptation_report.md` shows `0` leakage and the Before-vs.-After metrics.

- [ ] **Step 4: Run full Python test suite**

Run: `uv run pytest -v`
Expected: All existing + new Python tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/evaluate_adapted.py tests/test_evaluate_adapted.py
git commit -m "feat: add Before-vs-After domain adaptation evaluator and report"
```

---

### Task 4: Dual-Profile Config & Per-Model Feature Spec in `capstone-middleware/`

**Files:**
- Copy: `capstone-ml/artifacts/adapted/models/*.onnx` -> `capstone-middleware/models/`
- Copy: `capstone-ml/artifacts/adapted/{feature_spec.json,model_manifest.json}` -> `capstone-middleware/config/adapted/`
- Modify: `capstone-middleware/src/config.ts`
- Modify: `capstone-middleware/src/ml/classifier.ts`
- Modify: `capstone-middleware/tests/config.test.ts`
- Modify: `capstone-middleware/tests/classifier.test.ts`

**Interfaces:**
- Produces in `src/config.ts`:
  - `export const ALL_MODEL_NAMES = ["rf", "xgb", "mlp", "rf_adapted", "xgb_adapted", "mlp_adapted"] as const;`
  - `export type ModelName = (typeof ALL_MODEL_NAMES)[number];`
  - `export function isModelName(value: string): value is ModelName`
  - `AppConfig` extended with `adaptedModelsDir: string`, `adaptedFeatureSpecPath: string`, `adaptedManifestPath: string`
- Produces in `src/ml/classifier.ts`:
  - `CreateOnnxClassifierOptions` extended with optional `adaptedModelsDir?: string`, `adaptedFeatureSpecPath?: string`, `adaptedManifestPath?: string`

- [ ] **Step 1: Write the failing config & dual-profile classifier tests**

Update `tests/config.test.ts` to test `ML_MODEL: "xgb_adapted"`, `isModelName("rf_adapted") === true`, and default adapted paths; update `tests/classifier.test.ts` to test loading all 6 models (when adapted artifacts exist), verifying `xgb_adapted` classifies nested benign REST JSON (`{ orderId: "ORD-1", items: [{ sku: "ITEM-38", qty: 2 }] }`) as `BENIGN` and `<script>alert(1)</script>` as `ATTACK`, and verifying `createOnnxClassifier` still loads baseline models cleanly when `adaptedManifestPath` points to a non-existent path while throwing if `defaultModel: "xgb_adapted"` and `adaptedManifestPath` is missing.

- [ ] **Step 2: Run tests to verify they fail**

Run: `bun test tests/config.test.ts tests/classifier.test.ts` (from `capstone-middleware/`)
Expected: FAIL because `xgb_adapted` is rejected by `loadConfig` and `classifier.ts` does not load adapted models.

- [ ] **Step 3: Copy adapted artifacts and update `src/config.ts` + `src/ml/classifier.ts`**

1. Copy `rf_adapted.onnx`, `xgb_adapted.onnx`, `mlp_adapted.onnx` to `capstone-middleware/models/` and `feature_spec.json`, `model_manifest.json` to `capstone-middleware/config/adapted/`.
2. Update `src/config.ts` with `ALL_MODEL_NAMES`, `isModelName`, and `adaptedModelsDir` / `adaptedFeatureSpecPath` / `adaptedManifestPath` (`ADAPTED_MODELS_DIR`, `ADAPTED_FEATURE_SPEC_PATH`, `ADAPTED_MANIFEST_PATH`).
3. Update `src/ml/classifier.ts` so each loaded model keeps `{ session, spec, threshold }` in a `Map<ModelName, LoadedProfile>`. Load baseline models from `(featureSpecPath, manifestPath, modelsDir)`. If `adaptedManifestPath` and `adaptedFeatureSpecPath` exist (`existsSync`), load `rf_adapted`, `xgb_adapted`, `mlp_adapted` with their own `spec`; if `defaultModel` is not in the loaded map after loading, throw a clear startup error.

- [ ] **Step 4: Run tests and typecheck to verify they pass**

Run: `bun test tests/config.test.ts tests/classifier.test.ts; bunx tsc --noEmit`
Expected: All config and classifier tests pass, 0 TypeScript errors.

- [ ] **Step 5: Commit**

```bash
git add models config/adapted src/config.ts src/ml/classifier.ts tests/config.test.ts tests/classifier.test.ts
git commit -m "feat: add dual-profile baseline and adapted ONNX model loading"
```

---

### Task 5: Wire Adapted Models Across Middleware, Admin, Replay & Verify Live Comparison

**Files:**
- Modify: `capstone-middleware/src/middleware/ml-guard.ts`
- Modify: `capstone-middleware/src/routes/admin.ts`
- Modify: `capstone-middleware/src/index.ts`
- Modify: `capstone-middleware/scripts/replay.ts`
- Modify: `capstone-middleware/README.md`
- Modify: `capstone-middleware/tests/ml-guard.test.ts`
- Modify: `capstone-middleware/tests/app.test.ts`

**Interfaces:**
- Consumes: `isModelName`, `AppConfig` (`src/config.ts`), `createOnnxClassifier` (`src/ml/classifier.ts`).

- [ ] **Step 1: Write the failing middleware & app tests for `xgb_adapted`**

Add a test in `tests/ml-guard.test.ts` verifying `X-ML-Model: xgb_adapted` passes benign REST JSON (`{ orderId: "ORD-1", items: [{ sku: "ITEM-38", qty: 2 }] }`) with `201` (`ALLOWED`) while blocking `<script>alert(1)</script>` with `403`, and add a test in `tests/app.test.ts` querying `/admin/metrics?model=xgb_adapted` and `/admin/threats?model=xgb_adapted`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `bun test tests/ml-guard.test.ts tests/app.test.ts`
Expected: FAIL with `400` (`invalid_ml_override_header` / `invalid_query_param`) because `ml-guard.ts` and `admin.ts` only allow `["rf", "xgb", "mlp"]`.

- [ ] **Step 3: Centralize `isModelName` across `ml-guard.ts`, `admin.ts`, `replay.ts`, pass adapted paths in `index.ts`, and update `README.md`**

- Replace local `VALID_MODELS` sets in `src/middleware/ml-guard.ts`, `src/routes/admin.ts`, and `scripts/replay.ts` with `isModelName` from `src/config.ts`.
- Pass `adaptedModelsDir`, `adaptedFeatureSpecPath`, `adaptedManifestPath` into `createOnnxClassifier(...)` in `src/index.ts` and `tests/ml-guard.test.ts` / `tests/app.test.ts`.
- Document `--model xgb_adapted` side-by-side comparison in `README.md` (zero emojis, standard layout).

- [ ] **Step 4: Run full test suite, typecheck, and live Before-vs.-After HTTP replay**

1. Run: `bun test; bunx tsc --noEmit`
   Expected: All tests pass, 0 TypeScript errors.
2. Live comparison against running Bun server (`NO_PROXY=localhost,127.0.0.1`):
   - `bun run scripts/replay.ts --suite rest-eval --model xgb --mode monitor --reset`
   - `bun run scripts/replay.ts --suite rest-eval --model xgb_adapted --mode block --reset`
   - `bun run scripts/replay.ts --suite builtin --model xgb_adapted --mode block --reset`
   Verify adapted `xgb_adapted` drops `rest-eval` FPR sharply while preserving `< 1 ms` `mlGuard` latency and blocking `<script>alert(1)</script>`.

- [ ] **Step 5: Commit**

```bash
git add src/middleware/ml-guard.ts src/routes/admin.ts src/index.ts scripts/replay.ts README.md tests/ml-guard.test.ts tests/app.test.ts
git commit -m "feat: support adapted models across mlGuard, admin routes, and replay CLI"
```
