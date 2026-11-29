# Capstone ML MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, reproducible ML pipeline in `capstone-ml/` that ingests CSIC 2010 and SR-BH 2020, extracts 1,008 deterministic features, trains and calibrates Random Forest, XGBoost, and baseline MLP models, exports `.onnx` graphs, and benchmarks cross-domain REST JSON degradation plus `onnxruntime-node` TypeScript parity and CPU latency.

**Architecture:** Python (`uv`, Python 3.12) fits a char n-gram TF-IDF vocabulary (`n=2..4`, `max_features=1000`) plus 8 lexical/entropy rules into `artifacts/feature_spec.json` and keeps feature matrices in `float32` `scipy.sparse.csr_matrix` format (safe for 8 GB RAM). The three balanced classifiers are exported to opset-15 `.onnx` (`zipmap=False`, input `"features"` `[None, 1008]`) and verified against a pure TypeScript `features.ts` + `onnxruntime-node` benchmark harness.

**Tech Stack:** Python 3.12 (`uv`), `scikit-learn`, `xgboost`, `scipy`, `pandas`, `pyarrow`, `skl2onnx`, `onnxmltools`, `onnxruntime`, `pytest`, Node.js 24 / Bun 1.4, TypeScript, `onnxruntime-node`, `vitest`.

**Spec:** `capstone-ml/docs/superpowers/specs/2026-11-29-capstone-ml-mvp-design.md`

## Global Constraints

- All code and artifacts stay inside `capstone-ml/` with its own `git` repo; academic `.docx`/`.pdf` files in the parent `Proposal Seminar/` directory are never tracked or modified.
- Sparse `float32` CSR matrices (`scipy.sparse.csr_matrix`) and `n_jobs=2` are used throughout training so peak RAM stays within 8 GB host limits.
- Feature vector dimension is strictly `1008` `float32` (`0..999` L2-normalized char n-gram TF-IDF, `1000..1007` dense statistical/lexical features).
- ONNX models (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) use opset 15, `zipmap=False`, input name `"features"` (`float32[None, 1008]`), outputs `"label"` (`int64[None]`) and `"probabilities"` (`float32[None, 2]`).
- Cross-runtime tolerances: Python-native vs. Python-ONNX `< 1e-4`; Python features vs. TypeScript features `< 1e-5`.
- Threshold calibration targets `FPR <= 0.01` (`1.0%`) on the unresampled `val` split.

## Review Focus

- Malformed percent-encoding (`%ZZ`, trailing `%2`) in raw URLs or bodies must never raise `ValueError` or `URIError` in Python or TypeScript.
- Double-URL-encoded attacks (`%2527%2520OR%25201%253D1`) must decode through at most 2 passes without over-decoding literal `%` characters beyond 2 iterations.
- Nested JSON payloads containing `null`, booleans, numbers, `\u003cscript\u003e`, and benign `{}`/`"`/`:` must flatten in sorted-key order identically in Python and TypeScript without inflating injection character ratios.
- Empty or whitespace-only requests must produce an all-zero `float32[1008]` vector with `shannon_entropy == 0.0` and zero division-by-zero NaNs.
- Case-insensitive SQL keyword regex (`\b(?:...|or|and)\b`) must use word boundaries so benign words like `"order"` or `"android"` yield `sql_kw_count == 0`.

---

### Task 1: Project Scaffold, Git Init, and Python/TS Tooling

**Files:**
- Create: `capstone-ml/.python-version`
- Create: `capstone-ml/.gitignore`
- Create: `capstone-ml/pyproject.toml`
- Create: `capstone-ml/src/__init__.py`
- Create: `capstone-ml/ts-harness/package.json`
- Create: `capstone-ml/ts-harness/tsconfig.json`
- Test: `capstone-ml/tests/test_smoke.py`

**Interfaces:**
- Produces: initialized `uv` Python 3.12 venv and `ts-harness/node_modules` with `onnxruntime-node`.

- [ ] **Step 1: Write the failing smoke test**

```python
# tests/test_smoke.py
def test_core_ml_dependencies_importable() -> None:
    import numpy
    import onnxruntime
    import pandas
    import scipy
    import skl2onnx
    import sklearn
    import xgboost
    import onnxmltools

    assert numpy.__version__
    assert onnxruntime.__version__
    assert pandas.__version__
    assert scipy.__version__
    assert skl2onnx.__version__
    assert sklearn.__version__
    assert xgboost.__version__
    assert onnxmltools.__version__
```

- [ ] **Step 2: Run smoke test to verify it fails before environment setup**

Run: `uv run pytest tests/test_smoke.py -v` (from `capstone-ml/`)
Expected: FAIL because `pyproject.toml` and `.venv` do not exist yet.

- [ ] **Step 3: Initialize standalone git repo and create project manifests**

Create inside `capstone-ml/`:
- `.python-version`: `3.12`
- `.gitignore`: ignore `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/`, `artifacts/`, `ts-harness/node_modules/`, `*.egg-info/`
- `pyproject.toml`: `requires-python = ">=3.12,<3.13"`, dependencies `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `xgboost`, `skl2onnx`, `onnxmltools`, `onnxconverter-common`, `onnxruntime`, `requests`, `tqdm`, dev dependency `pytest`
- `src/__init__.py`: empty package marker
- `ts-harness/package.json`: dependencies `onnxruntime-node`, devDependencies `typescript`, `tsx`, `vitest`, `@types/node`; scripts `test`, `parity`, `bench`
- `ts-harness/tsconfig.json`: strict ES2022 + NodeNext/Bundler settings for TS
- Run `git init` inside `capstone-ml/`, `uv sync --dev`, and `npm install` inside `ts-harness/` (outside sandbox for network package installs).

- [ ] **Step 4: Verify Python and TypeScript toolchains pass**

Run: `uv run pytest tests/test_smoke.py -v` and `npm --prefix ts-harness exec tsc -- --noEmit`
Expected: `1 passed` and zero TypeScript compiler errors.

- [ ] **Step 5: Commit**

```bash
git add .python-version .gitignore pyproject.toml uv.lock src/__init__.py ts-harness/package.json ts-harness/package-lock.json ts-harness/tsconfig.json tests/test_smoke.py docs/
git commit -m "chore: scaffold capstone-ml Python 3.12 and TypeScript harness"
```

---

### Task 2: Canonicalizer and Deterministic Feature Extractor

**Files:**
- Create: `capstone-ml/src/features.py`
- Test: `capstone-ml/tests/test_features.py`

**Interfaces:**
- Consumes: raw request dicts `{method, path, query_string, body}`.
- Produces:
  - `SQL_KEYWORD_PATTERN: str` and `XSS_KEYWORD_PATTERN: str`
  - `safe_url_decode(text: str, max_passes: int = 2) -> str`
  - `flatten_json_body(body: str) -> str | None`
  - `canonicalize_request(method: str, path: str, query_string: str, body: str) -> str`
  - `compute_dense_features(text: str, sql_regex: re.Pattern[str], xss_regex: re.Pattern[str]) -> np.ndarray` (`shape=(8,)`, `dtype=np.float32`)
  - `FeatureSpec` dataclass (`vocab: dict[str, int]`, `idf: list[float]`, `ngram_range: tuple[int, int]`, `sql_pattern: str`, `xss_pattern: str`)
  - `FeatureExtractor.fit(texts: Sequence[str]) -> FeatureExtractor`
  - `FeatureExtractor.transform(texts: Sequence[str]) -> csr_matrix` (`shape=(n, 1008)`, `dtype=np.float32`)
  - `FeatureExtractor.save_spec(path: Path) -> None`
  - `FeatureExtractor.load_spec(path: Path) -> FeatureExtractor`

- [ ] **Step 1: Write failing tests covering extraction and all 5 Review Focus edge cases**

```python
# tests/test_features.py
import re
import numpy as np
from pathlib import Path
from src.features import (
    FeatureExtractor,
    SQL_KEYWORD_PATTERN,
    XSS_KEYWORD_PATTERN,
    canonicalize_request,
    compute_dense_features,
    safe_url_decode,
)

def test_malformed_and_double_url_decoding() -> None:
    assert safe_url_decode("q=%ZZbad%2", max_passes=2) == "q=%ZZbad%2"
    assert safe_url_decode("id=%2527%2520OR%25201%253D1", max_passes=2) == "id=' OR 1=1"
    assert safe_url_decode("x=%252527", max_passes=2) == "x=%27"

def test_json_flattening_and_unicode_escape_determinism() -> None:
    body = '{"z": true, "a": null, "nested": {"msg": "\\u003cscript\\u003ealert(1)\\u003c/script\\u003e", "n": 42}}'
    out = canonicalize_request("POST", "/api/v1/comment", "", body)
    assert out == "a=&nested.msg=<script>alert(1)</script>&nested.n=42&z=true"

def test_empty_request_zero_vector_no_nans() -> None:
    dense = compute_dense_features("", re.compile(SQL_KEYWORD_PATTERN, re.I), re.compile(XSS_KEYWORD_PATTERN, re.I))
    assert dense.dtype == np.float32
    assert dense.shape == (8,)
    assert np.all(dense == 0.0)

def test_sql_word_boundaries_ignore_order_and_android() -> None:
    dense = compute_dense_features(
        "product=android order status",
        re.compile(SQL_KEYWORD_PATTERN, re.I),
        re.compile(XSS_KEYWORD_PATTERN, re.I),
    )
    assert dense[5] == 0.0  # sql_kw_count

def test_fit_transform_save_load_roundtrip(tmp_path: Path) -> None:
    texts = [
        "username=alice&role=member",
        "id=1' UNION SELECT password FROM users--",
        "q=<svg onload=alert(1)>",
    ]
    ext = FeatureExtractor(max_features=1000).fit(texts)
    X1 = ext.transform(texts)
    assert X1.shape == (3, 1008)
    assert X1.dtype == np.float32

    spec_path = tmp_path / "feature_spec.json"
    ext.save_spec(spec_path)
    ext2 = FeatureExtractor.load_spec(spec_path)
    X2 = ext2.transform(texts)
    assert np.allclose(X1.toarray(), X2.toarray(), atol=1e-6)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features'`.

- [ ] **Step 3: Implement `src/features.py`**

Implement `safe_url_decode` (catching malformed `%` by only decoding valid `%[0-9a-fA-F]{2}` escapes and `+` -> space), `flatten_json_body` (sorted dict keys, indexed array elements, `""` for `None`, `"true"`/`"false"` for `bool`), `canonicalize_request`, `compute_dense_features` (matching exact index order `shannon_entropy`, `total_length`, `max_token_length`, `digit_ratio`, `special_char_ratio`, `sql_kw_count`, `xss_kw_count`, `kw_density`), and `FeatureExtractor` (note: always pad TF-IDF matrix to exact `1000` columns even if `fit` sees fewer than 1,000 n-grams in small unit tests, so output width is always `1008`).

- [ ] **Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_features.py -v`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: add canonicalizer and deterministic 1008-dim feature extractor"
```

---

### Task 3: Dataset Downloader and Unified Corpus Preparation

**Files:**
- Create: `capstone-ml/src/download_datasets.py`
- Create: `capstone-ml/src/prepare_data.py`
- Test: `capstone-ml/tests/test_prepare_data.py`

**Interfaces:**
- Consumes: `canonicalize_request` from `src.features`.
- Produces:
  - `parse_csic_file(path: Path, label: int) -> list[dict]`
  - `filter_srbh_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]`
  - `deduplicate_and_split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]`
  - CLI `uv run python -m src.download_datasets` -> populates `data/raw/csic2010/` and `data/raw/srbh2020/`
  - CLI `uv run python -m src.prepare_data` -> writes `data/processed/{train,val,test}.parquet` and `data/processed/dataset_stats.json`

- [ ] **Step 1: Write failing tests for CSIC parser, SR-BH CAPEC filtering, and dedup/split hygiene**

```python
# tests/test_prepare_data.py
import pandas as pd
from pathlib import Path
from src.prepare_data import deduplicate_and_split, filter_srbh_dataframe, parse_csic_file

def test_parse_csic_raw_http_blocks(tmp_path: Path) -> None:
    sample = (
        "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=Jam HTTP/1.1\n"
        "Host: localhost:8080\n\n"
        "POST http://localhost:8080/tienda1/publico/autenticar.jsp HTTP/1.1\n"
        "Content-Length: 19\n\n"
        "modo=login&id=1'%20OR%201=1\n\n"
    )
    p = tmp_path / "sample.txt"
    p.write_text(sample, encoding="utf-8")
    rows = parse_csic_file(p, label=0)
    assert len(rows) == 2
    assert rows[0]["method"] == "GET"
    assert rows[0]["query_string"] == "id=2&nombre=Jam"
    assert rows[1]["method"] == "POST"
    assert rows[1]["body"] == "modo=login&id=1'%20OR%201=1"

def test_filter_srbh_keeps_only_normal_sqli_xss() -> None:
    df = pd.DataFrame([
        {"method": "GET", "path": "/a", "query_string": "x=1", "body": "", "capec_labels": "Normal"},
        {"method": "GET", "path": "/b", "query_string": "id=1'", "body": "", "capec_labels": "SQL Injection"},
        {"method": "POST", "path": "/c", "query_string": "", "body": "<script>alert(1)</script>", "capec_labels": "XSS"},
        {"method": "GET", "path": "/d", "query_string": "f=../../etc/passwd", "body": "", "capec_labels": "Path Traversal"},
    ])
    filtered, stats = filter_srbh_dataframe(df)
    assert len(filtered) == 3
    assert list(filtered["label"]) == [0, 1, 1]
    assert stats["dropped_non_sqli_xss"] == 1

def test_dedup_prevents_leakage_and_drops_conflicting_labels() -> None:
    rows = [
        {"method": "GET", "path": "/a", "query_string": "id=1", "body": "", "label": 0, "source": "csic2010"},
        {"method": "GET", "path": "/a", "query_string": "id=1", "body": "", "label": 0, "source": "csic2010"},
        {"method": "GET", "path": "/b", "query_string": "x=bad", "body": "", "label": 0, "source": "csic2010"},
        {"method": "GET", "path": "/b", "query_string": "x=bad", "body": "", "label": 1, "source": "srbh2020"},
    ] + [
        {"method": "GET", "path": f"/n{i}", "query_string": f"k={i}", "body": "", "label": 0, "source": "csic2010"}
        for i in range(18)
    ] + [
        {"method": "GET", "path": f"/atk{i}", "query_string": f"id={i}' OR 1=1", "body": "", "label": 1, "source": "srbh2020"}
        for i in range(10)
    ]
    tr, va, te, stats = deduplicate_and_split(pd.DataFrame(rows), seed=42)
    assert stats["dropped_conflicting_duplicates"] == 1
    assert set(tr["canonical_text"]).isdisjoint(set(va["canonical_text"]))
    assert set(tr["canonical_text"]).isdisjoint(set(te["canonical_text"]))
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_prepare_data.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/download_datasets.py` and `src/prepare_data.py`**

- `download_datasets.py`: downloads CSIC 2010 raw files from `Kiinitix/HTTP-CSIC-2010` (or `msudol/Web-Application-Attack-Datasets` fallback) and queries Harvard Dataverse API (`https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/OGOIXX`) to download the SR-BH 2020 CSV/archive with progress and checksum/size check.
- `prepare_data.py`: parses both datasets into unified schema `(method, path, query_string, body, label, source, canonical_text)`, handles SR-BH 2020 multi-label CAPEC columns flexibly (mapping `000 - Normal` -> `0`, SQLi/XSS CAPEC categories -> `1`, dropping other attacks), deduplicates cleanly before `70/15/15` stratified split, and writes parquet + `dataset_stats.json`.

- [ ] **Step 4: Run unit tests, then execute download & preparation**

Run: `uv run pytest tests/test_prepare_data.py -v`
Expected: `3 passed`.
Then run `uv run python -m src.download_datasets` (with `BypassSandbox: true` for network download) and `uv run python -m src.prepare_data`, inspecting `data/processed/dataset_stats.json`.

- [ ] **Step 5: Commit**

```bash
git add src/download_datasets.py src/prepare_data.py tests/test_prepare_data.py
git commit -m "feat: add CSIC 2010 and SR-BH 2020 ingestion, filtering, and dedup split"
```

---

### Task 4: Training, Imbalance Handling, Threshold Calibration, and ONNX Export

**Files:**
- Create: `capstone-ml/src/train_export.py`
- Test: `capstone-ml/tests/test_train_export.py`

**Interfaces:**
- Consumes: `FeatureExtractor` (`src/features.py`), `data/processed/{train,val}.parquet`.
- Produces:
  - `oversample_minority(X: csr_matrix, y: np.ndarray, seed: int = 42) -> tuple[csr_matrix, np.ndarray]`
  - `calibrate_threshold(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float`
  - `export_to_onnx(model_name: str, estimator: Any, n_features: int, out_path: Path) -> None`
  - `verify_onnx_parity(estimator: Any, onnx_path: Path, X_sample: np.ndarray, tol: float = 1e-4) -> float`
  - `run_training_pipeline(processed_dir: Path, artifacts_dir: Path) -> dict`
  - Artifacts: `artifacts/feature_spec.json`, `artifacts/models/{rf,xgb,mlp}.onnx`, `artifacts/model_manifest.json`

- [ ] **Step 1: Write failing tests for imbalance oversampling, threshold calibration, and ONNX export parity**

```python
# tests/test_train_export.py
import numpy as np
import onnxruntime as ort
from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.train_export import calibrate_threshold, export_to_onnx, oversample_minority, verify_onnx_parity

def test_oversample_minority_balances_1_to_1() -> None:
    X = csr_matrix(np.eye(10, 1008, dtype=np.float32))
    y = np.array([0] * 8 + [1] * 2)
    X_bal, y_bal = oversample_minority(X, y, seed=42)
    assert X_bal.shape[0] == 16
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
    X_dense = rng.normal(size=(60, 1008)).astype(np.float32)
    y = (X_dense[:, 0] > 0).astype(np.int64)
    X_csr = csr_matrix(X_dense)

    models = {
        "rf": RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42).fit(X_csr, y),
        "xgb": XGBClassifier(n_estimators=10, max_depth=3, eval_metric="logloss", random_state=42).fit(X_csr, y),
        "mlp": Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(16,), max_iter=20, random_state=42)),
        ]).fit(X_csr, y),
    }

    for name, est in models.items():
        onnx_path = tmp_path / f"{name}.onnx"
        export_to_onnx(name, est, 1008, onnx_path)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].name == "features"
        diff = verify_onnx_parity(est, onnx_path, X_dense[:10], tol=1e-4)
        assert diff < 1e-4
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_train_export.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/train_export.py`**

Implement `oversample_minority`, `calibrate_threshold` (sweeping candidate thresholds on `val` `P(y=1)` to maximize F1/recall subject to `FPR <= max_fpr`), `export_to_onnx` (using `skl2onnx.convert_sklearn` with `options={id(est): {"zipmap": False}}` for RF/MLP and `onnxmltools.convert_xgboost` with `zipmap=False` + input `"features"` `FloatTensorType([None, 1008])`, opset 15 — also ensure `onnxmltools` XGBoost feature names are normalized to `f0..f1007`), `verify_onnx_parity`, and `run_training_pipeline` (training both unweighted and balanced RF/XGB/MLP for ablation, exporting balanced models, saving `model_manifest.json`).

- [ ] **Step 4: Run unit tests, then run full training & ONNX export**

Run: `uv run pytest tests/test_train_export.py -v`
Expected: `3 passed`.
Then run `uv run python -m src.train_export` and verify `artifacts/models/{rf,xgb,mlp}.onnx`, `artifacts/feature_spec.json`, and `artifacts/model_manifest.json` exist with ONNX parity `< 1e-4`.

- [ ] **Step 5: Commit**

```bash
git add src/train_export.py tests/test_train_export.py
git commit -m "feat: train RF/XGB/MLP with imbalance handling, calibration, and ONNX export"
```

---

### Task 5: Synthetic REST JSON Evaluation Suite and Degradation Report

**Files:**
- Create: `capstone-ml/src/rest_eval_gen.py`
- Create: `capstone-ml/src/evaluate.py`
- Test: `capstone-ml/tests/test_evaluate.py`

**Interfaces:**
- Consumes: `FeatureExtractor`, `artifacts/models/*.onnx`, `artifacts/model_manifest.json`, `data/processed/test.parquet`.
- Produces:
  - `generate_rest_eval_dataset(n_benign: int = 250, n_attack: int = 250, seed: int = 42) -> list[dict]`
  - `compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict`
  - `evaluate_all(processed_dir: Path, rest_eval_path: Path, artifacts_dir: Path) -> dict`
  - Artifacts: `data/rest_eval/rest_api_eval.jsonl`, `artifacts/reports/evaluation_report.{json,md}`

- [ ] **Step 1: Write failing tests for REST eval generator and metric computation**

```python
# tests/test_evaluate.py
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
            json.loads(r["body"])  # every generated JSON body must be valid JSON

def test_compute_metrics_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["fpr"] == 0.0
    assert m["roc_auc"] == 1.0
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/rest_eval_gen.py` and `src/evaluate.py`**

- `rest_eval_gen.py`: generates ~250 realistic benign nested JSON/query REST API calls (auth, user profiles, e-commerce orders, markdown comments with quotes/code, search queries, UUIDs) and ~250 JSON/URL SQLi & XSS payloads (union, boolean, `SLEEP`/`WAITFOR`, `UN/**/ION`, double-URL-encoded, `<svg onload>`, `onerror=`, JSON-escaped `\u003cscript\u003e`).
- `evaluate.py`: runs ONNX inference on offline `test.parquet` and `rest_api_eval.jsonl` across all 3 models at both `0.5` and calibrated `tau`, records unweighted-vs-balanced offline ablation and offline-vs-REST degradation deltas ($\Delta$ Accuracy, Precision, Recall, F1, ROC-AUC, FPR), and saves `evaluation_report.json` + `evaluation_report.md`.

- [ ] **Step 4: Run unit tests, generate REST eval set, and produce evaluation report**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: `2 passed`.
Then run `uv run python -m src.rest_eval_gen` and `uv run python -m src.evaluate`, verifying `artifacts/reports/evaluation_report.md` renders complete numbers.

- [ ] **Step 5: Commit**

```bash
git add src/rest_eval_gen.py src/evaluate.py tests/test_evaluate.py
git commit -m "feat: add synthetic REST JSON eval generator and degradation report"
```

---

### Task 6: TypeScript Feature Parity and `onnxruntime-node` Latency Harness

**Files:**
- Create: `capstone-ml/src/export_parity_cases.py`
- Create: `capstone-ml/ts-harness/src/features.ts`
- Create: `capstone-ml/ts-harness/src/parity.ts`
- Create: `capstone-ml/ts-harness/src/bench.ts`
- Test: `capstone-ml/ts-harness/tests/features.test.ts`

**Interfaces:**
- Consumes: `artifacts/feature_spec.json`, `artifacts/models/{rf,xgb,mlp}.onnx`, `data/rest_eval/rest_api_eval.jsonl`.
- Produces:
  - `loadFeatureSpec(specPath: string): FeatureSpec`
  - `canonicalizeRequest(req: HttpRequestInput): string`
  - `extractFeatures(req: HttpRequestInput, spec: FeatureSpec): Float32Array`
  - Artifact: `artifacts/reports/latency_report.json` (`p50_ms`, `p95_ms`, `p99_ms`, `mean_ms`, `rps` per model)

- [ ] **Step 1: Write failing Vitest parity test**

```ts
// ts-harness/tests/features.test.ts
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { extractFeatures, loadFeatureSpec } from "../src/features.js";

describe("Python <-> TypeScript feature parity", () => {
  it("matches Python float32[1008] vectors within 1e-5 across 50 edge cases", () => {
    const spec = loadFeatureSpec(resolve("..", "artifacts", "feature_spec.json"));
    const cases = JSON.parse(readFileSync(resolve("..", "tests", "fixtures", "parity_cases.json"), "utf-8"));
    expect(cases.length).toBe(50);

    for (const c of cases) {
      const actual = extractFeatures(c.request, spec);
      expect(actual.length).toBe(1008);
      for (let i = 0; i < 1008; i++) {
        expect(Math.abs(actual[i] - c.expected[i])).toBeLessThan(1e-5);
      }
    }
  });
});
```

- [ ] **Step 2: Generate parity fixtures and run Vitest to verify failure**

Run `uv run python -m src.export_parity_cases` (after writing `export_parity_cases.py`), then `npm --prefix ts-harness test`
Expected: FAIL because `ts-harness/src/features.ts` does not exist yet.

- [ ] **Step 3: Implement `ts-harness/src/features.ts`, `parity.ts`, and `bench.ts`**

- `features.ts`: exact mirror of `src/features.py` (2-pass regex-safe `%XX` + `+` URL decoder, sorted-key JSON flattener, char n-gram sliding window `2..4` with `1 + ln(tf)` sublinear TF, IDF multiplication, L2 norm, and 8 exact dense features using `spec.sql_pattern` / `spec.xss_pattern`).
- `bench.ts`: loads `rf.onnx`, `xgb.onnx`, `mlp.onnx` with `onnxruntime-node`, runs 100 warmup iterations and 1,000 timed single-request `extractFeatures + session.run({ features: tensor })` calls over real REST JSON payloads, computing `p50`, `p95`, `p99`, `mean` ms and `rps` into `artifacts/reports/latency_report.json`.

- [ ] **Step 4: Run Vitest parity suite, full pytest suite, and ONNX latency benchmark**

Run:
- `uv run pytest -v`
- `npm --prefix ts-harness test`
- `npm --prefix ts-harness run bench`
Expected: All Python and TypeScript tests PASS, `max_abs_diff < 1e-5` across all 50 parity cases, and `latency_report.json` produced with `p50`/`p95`/`p99` timings.

- [ ] **Step 5: Commit**

```bash
git add src/export_parity_cases.py tests/fixtures/parity_cases.json ts-harness/src/ ts-harness/tests/
git commit -m "feat: add TypeScript feature parity verifier and ONNX CPU latency benchmark"
```
