# Domain Adaptation & Dual-Model Middleware Design Specification

**Date:** 2026-12-05
**Owner:** Tegar Wijaya Kusuma (Anggota B, integrated with Anggota C reference middleware)
**Scope:** Extend `capstone-ml/` with a leak-free REST JSON adaptation corpus, domain-adapted RF/XGB/MLP ONNX models (`*_adapted.onnx`), a Before-vs.-After empirical comparison report, and side-by-side baseline/adapted model serving in `capstone-middleware/`.

---

## 1. Goal and Non-Goals

### Goal
Prove and resolve the REST JSON distribution-shift degradation (`80%` normal FPR on frozen `xgb`) without losing the baseline evidence:
1. Train `rf_adapted`, `xgb_adapted`, and `mlp_adapted` on CSIC 2010 + SR-BH 2020 combined with a **disjoint, general-purpose REST JSON** training/validation corpus (plus an optional `--extra-jsonl` hook for Anggota A's captured testbed traffic).
2. Enforce a strict **zero-leakage gate** proving zero `canonical_text` overlap between adaptation splits and both held-out `data/rest_eval/rest_api_eval.jsonl` and `data/processed/test.parquet`.
3. Quantify **Before (Baseline) vs. After (Adapted)** accuracy, recall, F1, ROC-AUC, and FPR across `offline_test` and `rest_api_eval.jsonl`.
4. Serve both baseline (`rf`, `xgb`, `mlp`) and adapted (`rf_adapted`, `xgb_adapted`, `mlp_adapted`) models side-by-side in `capstone-middleware/` so live `curl` and `scripts/replay.ts` compare both on one running server.

### Explicit Non-Goals
- Overwriting or deleting the baseline models (`rf.onnx`, `xgb.onnx`, `mlp.onnx`) — baseline artifacts remain frozen for empirical comparison.
- Training on `rest_api_eval.jsonl` or domain-narrow e-commerce-only templates.
- Changing the 1,008-dim feature architecture (`1000` char n-gram TF-IDF `n=2..4` + `8` dense lexical/entropy features) or ONNX opset-15 contract.

---

## 2. Disjoint REST JSON Adaptation Corpus (`capstone-ml/src/rest_adapt_gen.py`)

### General REST Coverage (Anti-Schema-Overfitting)
To prevent the models from memorizing a single business domain (e.g., e-commerce keys only), `rest_adapt_gen.py` generates diverse general REST API payloads across unrelated schemas and paths:
- **Benign templates (`label=0`):**
  - Account & settings updates (`/v2/accounts/profile`, `/v2/workspaces/settings`) with nested objects, booleans, `null`, ISO timestamps, UUIDs, and arrays.
  - Ticketing & support notes (`/v2/tickets`, `/v2/notes`) with natural English/Indonesian prose containing benign punctuation (`;`, `'`, `"`, `(`, `)`) and benign words that overlap SQL/XSS keywords (`"select"`, `"update"`, `"order"`, `"where"`, `"and"`, `"or"`, `"alert"`).
  - Webhook / telemetry / catalog / invoice queries (`GET /v2/catalog/search`, `GET /v2/invoices`, `POST /v2/webhooks/dispatch`) with multi-param query strings, URL-encoded filters, and nested JSON arrays.
- **Attack templates (`label=1`, ~55% SQLi / ~45% XSS):**
  - SQLi across nested JSON fields, JSON arrays, form/URL bodies, single-encoded and double-URL-encoded query params (tautologies, `UNION SELECT`, `WAITFOR`/`SLEEP`/`BENCHMARK`, comment-obfuscated `UN/**/ION`, `extractvalue`).
  - XSS across nested JSON fields, JSON unicode-escaped `\u003c...\u003e`, and query strings — explicitly covering `<script>alert(1)</script>`, `<script src=...>`, `<img onerror=...>`, `<svg onload=...>`, `<iframe src=javascript:...>`, `<details open ontoggle=...>`, and `<body onfocus=...>`.

### Split Separation & Leakage Gate
- `generate_rest_adapt_splits(seed=1337)` builds:
  - `data/rest_adapt/rest_adapt_train.jsonl` (~4,000 deduplicated rows, 50% benign / 50% attack)
  - `data/rest_adapt/rest_adapt_val.jsonl` (~1,000 deduplicated rows, 50% benign / 50% attack)
- Optional `--extra-jsonl <path>` reads external `{method, path, query_string, body, label}` JSONL records (e.g., from Anggota A's testbed), canonicalizes and deduplicates them, and splits 80/20 into `rest_adapt_train` / `rest_adapt_val` before the leakage check.
- **Hard Leakage Assertion:** Because `canonicalize_request()` omits `path` whenever `query_string` or `body` is non-empty, `rest_adapt_gen.py` uses completely distinct JSON keys and query parameter names (never `q=`, `id=`, `user.search`, `filters[0].value`, `comment.text`, or `rest_eval_gen.py` prose strings). It canonicalizes every generated/ingested row via `canonicalize_request()` and asserts:
  1. `train_canonical_texts ∩ val_canonical_texts == ∅`
  2. `(train_canonical_texts ∪ val_canonical_texts) ∩ rest_eval_canonical_texts == ∅` (against `data/rest_eval/rest_api_eval.jsonl`)
  3. `(train_canonical_texts ∪ val_canonical_texts) ∩ offline_test_canonical_texts == ∅` (against `data/processed/test.parquet`)

---

## 3. Domain-Adapted Training & Dual-Slice Calibration (`capstone-ml/src/adapt_train.py`)

### Training Data Composition
- Loads legacy `data/processed/train.parquet` (`177,230` rows) and `data/rest_adapt/rest_adapt_train.jsonl`.
- Repeats the `rest_adapt_train` slice by `rest_repeat` (default `4`, yielding ~`16,000` REST rows alongside `177,230` legacy rows) so REST JSON syntax is represented uniformly across RF, XGBoost, and MLP without modifying `MLPClassifier`'s `sample_weight` compatibility.
- Fits a fresh `FeatureExtractor(max_features=1000)` on the combined training `canonical_text` corpus and writes `artifacts/adapted/feature_spec.json`.

### Dual-Slice Threshold Calibration
- Evaluates balanced candidate models (`rf_adapted`, `xgb_adapted`, `mlp_adapted`) separately on:
  - `val.parquet` (legacy HTTP validation split)
  - `rest_adapt_val.jsonl` (unseen REST JSON validation split)
- `calibrate_dual_threshold(y_leg, p_leg, y_rest, p_rest, max_fpr=0.01)` sweeps candidate thresholds $\tau \in (0, 1]$ and selects the threshold maximizing `(min(tpr_leg, tpr_rest), mean_f1)` subject to **both** `fpr_leg <= max_fpr` and `fpr_rest <= max_fpr` (falling back to minimizing `max(fpr_leg, fpr_rest)` only if no threshold satisfies `<= 0.01` on both slices simultaneously).

### Artifact Outputs (`capstone-ml/artifacts/adapted/`)
- `artifacts/adapted/feature_spec.json`
- `artifacts/adapted/models/rf_adapted.onnx`
- `artifacts/adapted/models/xgb_adapted.onnx`
- `artifacts/adapted/models/mlp_adapted.onnx`
- `artifacts/adapted/model_manifest.json` (same schema as baseline `model_manifest.json`, keyed by `rf_adapted`, `xgb_adapted`, `mlp_adapted`, plus `rest_repeat`, `rest_train_rows`, `rest_val_rows`, and `val_rest_calibrated` metrics).
- Verifies Python-native vs. ONNX parity `< 1e-4` on 200 validation samples for every adapted model.

---

## 4. Before vs. After Comparison Report (`capstone-ml/src/evaluate_adapted.py`)

Evaluates all 3 baseline models (`artifacts/`) and all 3 adapted models (`artifacts/adapted/`) against the **exact same** two test sets:
1. `data/processed/test.parquet` (`offline_test`, `37,979` rows)
2. `data/rest_eval/rest_api_eval.jsonl` (`rest_eval`, `500` rows)

Writes `artifacts/reports/adaptation_report.json` and `artifacts/reports/adaptation_report.md` containing:
- Leakage verification counts (`0` overlap confirmed).
- Side-by-side **Before vs. After** comparison table (`offline_test` and `rest_eval` Accuracy, Precision, Recall, F1, ROC-AUC, FPR, plus $\Delta$ improvement).
- REST breakdown (`Normal FPR`, `SQLi Recall`, `XSS Recall`) showing recovery on both benign REST JSON and `<script>` XSS cases.

---

## 5. Dual-Profile Serving in `capstone-middleware/`

### Artifacts & Layout
Adapted artifacts are copied into `capstone-middleware/`:
- `models/rf_adapted.onnx`, `models/xgb_adapted.onnx`, `models/mlp_adapted.onnx`
- `config/adapted/feature_spec.json`, `config/adapted/model_manifest.json`

### Code Changes (`capstone-middleware/`)
1. `src/config.ts`:
   - Extend `ModelName` to `"rf" | "xgb" | "mlp" | "rf_adapted" | "xgb_adapted" | "mlp_adapted"`.
   - Add `adaptedModelsDir` (default `"models"`), `adaptedFeatureSpecPath` (default `"config/adapted/feature_spec.json"`), `adaptedManifestPath` (default `"config/adapted/model_manifest.json"`).
2. `src/ml/classifier.ts`:
   - Store a `{ session, spec, threshold }` profile per loaded model instead of a single shared `spec`.
   - Load baseline models from `(featureSpecPath, manifestPath, modelsDir)`. If `adaptedManifestPath` and `adaptedFeatureSpecPath` exist on disk, also load `rf_adapted`, `xgb_adapted`, `mlp_adapted` (still failing fast if `defaultModel` requests an adapted model whose files are missing).
3. `src/middleware/ml-guard.ts`, `src/routes/admin.ts`, `scripts/replay.ts`:
   - Accept all valid `ModelName` values (`rf`, `xgb`, `mlp`, `rf_adapted`, `xgb_adapted`, `mlp_adapted`) in `X-ML-Model`, `/admin/threats?model=`, `/admin/metrics?model=`, and `scripts/replay.ts --model`.
   - No changes to `src/ml/features.ts`, SQLite schema, or middleware blocking/logging behavior.

---

## 6. Verification Strategy

- **Python (`capstone-ml/`, `uv run pytest`):**
  - `tests/test_rest_adapt_gen.py`: Verifies balanced split generation, `--extra-jsonl` ingestion, and strict zero `canonical_text` overlap against `rest_api_eval.jsonl` and `test.parquet`.
  - `tests/test_adapt_train.py`: Verifies `calibrate_dual_threshold` enforces `FPR <= max_fpr` on both slices and runs an end-to-end mini-pipeline smoke test exporting ONNX + verifying parity `< 1e-4`.
  - `tests/test_evaluate_adapted.py`: Verifies Before-vs.-After report generation on synthetic baseline + adapted fixtures.
- **TypeScript (`capstone-middleware/`, `bun test` + `bunx tsc --noEmit`):**
  - Verifies dual-spec `OnnxClassifier` loads both baseline (`xgb`) and adapted (`xgb_adapted`) with distinct `feature_spec.json` files.
  - Verifies live `scripts/replay.ts --suite rest-eval --model xgb --mode monitor` vs `--model xgb_adapted --mode block` side-by-side on one running server, plus `builtin` suite passing benign REST JSON and blocking `<script>alert(1)</script>`.
