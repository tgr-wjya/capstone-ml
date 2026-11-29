# Capstone ML MVP Design Specification (Anggota B)

**Date:** 2026-11-29  
**Owner:** Anggota B (Tegar Wijaya Kusuma)  
**Scope:** Standalone machine learning pipeline for REST API SQLi/XSS detection, cross-runtime ONNX export, TypeScript parity verification, and empirical metric/latency degradation evaluation.

---

## 1. Goal and Non-Goals

### Goal
Deliver a self-contained, reproducible ML pipeline in `capstone-ml/` that trains, balances, calibrates, exports to ONNX, and benchmarks Random Forest, XGBoost, and baseline MLP models on CSIC 2010 and SR-BH 2020, then quantifies classification degradation on structured REST JSON traffic and sub-millisecond CPU inference latency in `onnxruntime-node` — with zero dependency on Anggota A or Anggota C.

### Explicit Non-Goals (Deferred Post-MVP / Tugas Akhir)
- Hyperparameter grid or Optuna tuning sweeps
- Multi-resampler comparison matrix (SMOTE vs. ADASYN vs. Tomek links)
- External CLI adapters for Anggota A's custom log formats
- Packaging `ts-harness` as a published npm package or full HTTP gateway server

---

## 2. Workspace Layout and Toolchain Isolation

All code and artifacts live under `capstone-ml/` inside `Proposal Seminar/`, isolated from academic `.docx`/`.pdf` deliverables in the parent directory.

```text
capstone-ml/
├── .python-version              # 3.12
├── .gitignore                   # excludes data/, artifacts/, .venv/, node_modules/
├── pyproject.toml               # uv dependencies
├── docs/superpowers/
│   ├── specs/                   # this spec
│   └── plans/                   # implementation plan
├── src/
│   ├── __init__.py
│   ├── download_datasets.py     # fetch CSIC 2010 & SR-BH 2020
│   ├── prepare_data.py          # parse, filter SQLi/XSS, dedup, 70/15/15 split
│   ├── features.py              # canonicalize + 1,008-dim float32 feature extractor
│   ├── train_export.py          # train RF/XGB/MLP, calibrate, export ONNX + parity
│   ├── rest_eval_gen.py         # synthetic REST JSON + URL eval suite (~500 rows)
│   └── evaluate.py              # offline vs. REST degradation & report generator
├── tests/                       # pytest unit & parity tests
├── ts-harness/
│   ├── package.json             # onnxruntime-node, tsx/vitest
│   ├── src/features.ts          # deterministic TS mirror of features.py
│   ├── src/parity.ts            # CLI/test comparing TS vs Python feature vectors
│   └── src/bench.ts             # onnxruntime-node p50/p95/p99 latency benchmark
├── data/                        # gitignored (raw, processed, rest_eval)
└── artifacts/                   # gitignored (models/*.onnx, feature_spec.json, reports/)
```

**Runtime versions:** Python `3.12` via `uv`, Node `v24.x` / Bun `1.4.x` with `onnxruntime-node`.

---

## 3. Dataset Pipeline and Split Hygiene (Dosen Checklist #11)

### Sources
1. **CSIC 2010:** Public raw HTTP traffic (`normalTrafficTraining.txt`, `normalTrafficTest.txt`, `anomalousTrafficTest.txt`), parsed into `{method, path, query_string, body, label}` (`0` = Normal, `1` = Anomalous).
2. **SR-BH 2020:** Harvard Dataverse (`DOI: 10.7910/DVN/OGOIXX`), parsed into HTTP request fields and CAPEC labels. Filtered strictly to `Normal` (`0`) vs. `SQLi` and `XSS` (`1`). Non-injection CAPEC rows (e.g., path traversal, command injection) and malformed rows are dropped and explicitly counted.

### Leakage Prevention and Splitting
- Canonicalize every request string first, then **deduplicate** on `(canonical_text, label)` before splitting (resolving conflicting labels by dropping ambiguous duplicates and logging the count).
- Perform a stratified `70% train / 15% val / 15% test` split (`random_state=42`) on the unified deduplicated corpus (and store dataset source tags `csic2010` / `srbh2020` for per-source breakdown).
- Output `data/processed/dataset_stats.json` recording raw counts, filtered counts, deduplicated counts, split sizes, and class imbalance ratios.

---

## 4. Canonical Normalization and `feature_spec.json` Contract

Both Python (`src/features.py`) and TypeScript (`ts-harness/src/features.ts`) implement the exact same two-stage pipeline governed by `artifacts/feature_spec.json`.

### Stage 1: Request Canonicalization
Given `{method, path, query_string, body}`:
1. **Safe URL decode:** Iteratively decode `query_string` up to 2 passes (`+` treated as space, malformed `%` sequences left intact without throwing).
2. **Body normalization:** If `body` is non-empty and parses as JSON (`object` or `array`), recursively traverse leaves in sorted-key order (array indices in order) and emit `key=value` tokens joined by `&` (using `""` for `null`, `"true"`/`"false"` for booleans, and standard string representation for numbers; JSON `\uXXXX` escapes are resolved by the parser before inspection). Otherwise apply safe URL decode (max 2 passes) to `body`.
3. **Canonical text:** Join non-empty `[decoded_query, normalized_body]` with `\n`; if both are empty, use decoded `path`.

### Stage 2: Feature Vector (`float32[1, 1008]`)
- **Indices `0..999` (Character N-Gram TF-IDF):**
  - `analyzer="char"`, `ngram_range=(2, 4)`, `max_features=1000`, `lowercase=True`, `sublinear_tf=True`, `norm="l2"`.
  - Fitted strictly on `train` split; vocabulary (`ngram -> index`) and `idf` weights exported into `feature_spec.json`.
  - Note: TF-IDF L2 normalization applies strictly to the 1,000-dim n-gram vector (`0..999`), matching scikit-learn `TfidfVectorizer` before concatenating the 8 dense features.
- **Indices `1000..1007` (8 Dense Lexical/Statistical Features):**
  1. `shannon_entropy`: $-\sum p_c \log_2 p_c$ over characters of canonical text (`0.0` if empty).
  2. `total_length`: character count of canonical text.
  3. `max_token_length`: character length of longest whitespace-delimited token (`0` if empty).
  4. `digit_ratio`: ASCII digit count / `max(total_length, 1)`.
  5. `special_char_ratio`: count of characters in `{'\'', '"', ';', '<', '>', '=', '(', ')'}` / `max(total_length, 1)`.
  6. `sql_kw_count`: non-overlapping case-insensitive regex match count (`re.findall` / `RegExp(..., "gi")`) for `SQL_KEYWORDS` regex stored in `feature_spec.json` (`\b(?:select|union|insert|update|delete|drop|sleep|benchmark|where|having|waitfor|exec|or|and)\b`).
  7. `xss_kw_count`: non-overlapping case-insensitive regex match count for `XSS_KEYWORDS` regex stored in `feature_spec.json` (`<script|onerror|onload|alert\(|prompt\(|confirm\(|javascript:|eval\(|document\.cookie|<svg|<iframe`).
  8. `kw_density`: `(sql_kw_count + xss_kw_count) / max(whitespace_token_count, 1)`.

---

## 5. Class Imbalance, Model Training, Calibration, and ONNX Export

### Models
1. `RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)`
2. `XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, eval_metric="logloss", random_state=42, n_jobs=-1)`
3. `Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=30, early_stopping=True, random_state=42))])`

### Class Imbalance Handling (Applied Strictly to `train`)
Train two variants per algorithm for ablation:
- **Unweighted Baseline:** raw `train` split.
- **Balanced:**
  - RF: `class_weight="balanced"`
  - XGBoost: `scale_pos_weight = n_neg / n_pos`
  - MLP: deterministic minority oversampling on `train` indices (`1:1` class balance, `random_state=42`) so `MLPClassifier` remains compatible across `scikit-learn` versions.

### Threshold Calibration
On the unresampled `val` split, sweep probabilities `P(y=1)` to find the lowest threshold $\tau$ achieving `FPR <= 0.01` (`1.0%`), maximizing recall/F1 without excessive false HTTP 403 blocks. Record both default (`0.5`) and calibrated (`tau`) in `artifacts/model_manifest.json`.

### ONNX Export and Python Parity
Export the three balanced models (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) at opset 15 with `zipmap=False` (input `features: float32[None, 1008]`, outputs `label: int64[None]`, `probabilities: float32[None, 2]`). Verify `onnxruntime` predictions match native Python probabilities within `max_abs_diff < 1e-4` across 100 validation samples.

---

## 6. Standalone REST JSON Benchmark, TS Parity, and Degradation Report

### Synthetic REST JSON + URL Eval Suite (`data/rest_eval/rest_api_eval.jsonl`)
Deterministic generator (`random_state=42`) producing ~500 labeled HTTP requests:
- ~250 realistic benign REST requests (nested JSON registration/checkout/profile payloads, code/markdown text containing benign punctuation, search queries, UUIDs, ISO timestamps).
- ~250 REST SQLi and XSS attack requests injected into nested JSON fields and query params (union, boolean blind, `SLEEP`/`WAITFOR`, `UN/**/ION`, double-URL-encoded, `<svg onload=...>`, event-handler XSS, JSON-escaped `\u003cscript\u003e`).

### Evaluation Outputs
- `artifacts/reports/evaluation_report.json` and `evaluation_report.md`:
  - Dataset & imbalance summary (raw vs. filtered vs. deduplicated).
  - Unweighted vs. Balanced ablation on offline `test`.
  - Offline `test` vs. REST JSON Eval metrics (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `FPR`) at `0.5` and calibrated $\tau$, plus $\Delta$ degradation.

### TypeScript Parity and Latency Harness (`ts-harness/`)
- **Parity check:** Python exports 50 edge-case test vectors (`tests/fixtures/parity_cases.json`); TypeScript `features.ts` must reproduce all 1,008 dimensions within `max_abs_diff < 1e-5`.
- **Latency benchmark:** `bench.ts` loads `rf.onnx`, `xgb.onnx`, `mlp.onnx` via `onnxruntime-node`, runs 100 warmup iterations + 1,000 timed single-request iterations (canonicalize + extract + `session.run`), and outputs `p50`, `p95`, `p99` ms and req/s.
