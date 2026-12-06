# Capstone ML: REST API SQLi/XSS Detection

This repository contains a reproducible machine-learning pipeline for
classifying HTTP requests as **normal** or potentially malicious, with a focus
on **SQL injection (SQLi)** and **cross-site scripting (XSS)**. It combines
public HTTP-traffic datasets, deterministic request normalization and feature
extraction, model training, ONNX export, and a TypeScript runtime harness.

The project also investigates a practical deployment problem: a classifier
trained on traditional HTTP datasets may incorrectly flag benign JSON API
requests. A separate adaptation workflow trains and evaluates models using
disjoint synthetic REST/JSON traffic.

**Author:** Tegar Wijaya Kusuma  
**Student ID:** 41523010217

## At a glance

| Item                 | Current implementation                                                                                |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| Task                 | Binary request classification: normal (0) vs SQLi/XSS (1)                                             |
| Source datasets      | CSIC 2010 and SR-BH 2020 (Harvard Dataverse)                                                          |
| Input representation | 1,008 features: 1,000 character TF-IDF features plus 8 lexical/statistical features                   |
| Models               | Random Forest, XGBoost, and an MLP baseline                                                           |
| Model interchange    | ONNX, opset 15                                                                                        |
| Evaluation           | Held-out offline test data and a separate 500-request synthetic REST/JSON set                         |
| Cross-runtime checks | Python model/ONNX parity and Python/TypeScript feature parity                                         |
| Runtime benchmark    | CPU latency harness using `onnxruntime-node`; run results are not currently present in the repository |

## How it works

1. **Download and parse data.** The pipeline obtains the CSIC 2010 HTTP dump
   and SR-BH 2020 dataset. SR-BH records are filtered to normal traffic and
   SQLi/XSS; unrelated attack categories are excluded.
2. **Normalize and split.** Requests are converted to canonical text, including
   URL decoding and deterministic flattening of JSON bodies. Conflicting
   labels and duplicate canonical requests are removed before a stratified
   70/15/15 train/validation/test split (seed `42`).
3. **Extract features.** A character-level TF-IDF representation uses n-grams
   of sizes 2–4 and up to 1,000 learned features. Eight additional features
   capture properties such as entropy, length, digit/special-character ratios,
   and SQL/XSS keyword counts. The combined representation is a sparse,
   `float32` vector of 1,008 values.
4. **Train and calibrate models.** Random Forest, XGBoost, and MLP variants are
   trained with deterministic settings. The implementation compares
   unweighted and class-balanced training, then calibrates a decision threshold
   against validation data with a target false-positive rate (FPR) of at most
   1% where possible.
5. **Export and verify.** Balanced models are exported to ONNX. Python
   probabilities are compared with ONNX Runtime probabilities, with a parity
   tolerance of `1e-4`.
6. **Evaluate domain shift.** The same model families are evaluated on the
   offline test split and a separate synthetic REST/JSON evaluation set. The
   report includes accuracy, precision, recall, F1, ROC-AUC, FPR, and breakdowns
   by data source and attack type.
7. **Adapt to REST/JSON.** An optional workflow generates a disjoint REST/JSON
   training and validation corpus, checks for canonical-text overlap with held-
   out data, and trains adapted models. Threshold calibration considers both
   legacy and REST validation slices.
8. **Check deployment-facing behavior.** A TypeScript implementation mirrors
   Python feature extraction; the harness verifies parity and measures
   end-to-end feature-extraction plus ONNX CPU inference latency.

## Benchmark status

There are **no generated datasets, trained model files, evaluation reports, or
latency reports currently available in this checkout**. The `data/` and
`artifacts/` directories are ignored by Git and are empty here, so final model
metrics cannot be independently reported from this repository snapshot.

The available, verifiable figures are:

| Figure                                       |                     Value | Context                                                                                                                                                                              |
| -------------------------------------------- | ------------------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Feature dimensions                           |                     1,008 | Implemented: 1,000 TF-IDF + 8 dense features                                                                                                                                         |
| Synthetic REST/JSON evaluation set           |              500 requests | Generator defaults to 250 normal + 250 attack requests; not a measured model score                                                                                                   |
| Adaptation corpus defaults                   |            5,000 requests | Generator defaults to 4,000 training + 1,000 validation requests; not a trained-data report                                                                                          |
| Python tests                                 |                 25 passed | Project virtual-environment Python running `pytest -q`                                                                                                                               |
| TypeScript tests                             | 1 passed; 50 parity cases | Vitest run via Node.js from `ts-harness`                                                                                                                                             |
| Preliminary REST false-positive figure       |                       80% | Cited in the domain-adaptation design document for a frozen baseline XGBoost model; the underlying report is absent here, so this is **not independently verified in this checkout** |
| Final accuracy / recall / F1 / ROC-AUC / FPR |             Not available | Requires running the data and training pipeline                                                                                                                                      |
| ONNX latency p50 / p95 / p99                 |             Not available | Requires running the TypeScript benchmark with generated artifacts                                                                                                                   |

The 1% FPR used for threshold calibration is a **validation target**, not a
claim that any model achieved that FPR on the test set. Similarly, the
preliminary 80% REST false-positive figure should not be treated as the final
result; the adaptation evaluation is designed to quantify whether the adapted
models improve it without degrading offline performance.

## Repository layout

```text
capstone-ml/
├── src/
│   ├── download_datasets.py    # Fetch CSIC 2010 and SR-BH 2020
│   ├── prepare_data.py         # Parse, filter, deduplicate, and split data
│   ├── features.py             # Canonicalization and 1,008-feature extractor
│   ├── train_export.py         # Train baseline models and export ONNX
│   ├── evaluate.py             # Offline vs REST/JSON evaluation
│   ├── rest_eval_gen.py        # Synthetic held-out REST/JSON benchmark set
│   ├── rest_adapt_gen.py       # Disjoint REST/JSON adaptation data
│   ├── adapt_train.py          # Train adapted models
│   ├── evaluate_adapted.py     # Before/after evaluation report
│   └── plot_reports.py         # Generate figures from evaluation reports
├── tests/                      # Python unit and integration tests
├── ts-harness/                 # TypeScript parity and ONNX CPU benchmark
├── docs/superpowers/            # Design specifications and implementation plans
├── data/                       # Downloaded/prepared data; Git-ignored
└── artifacts/                  # ONNX models/reports; Git-ignored
```

## Setup

Requirements:

- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/)
- Node.js and npm for the TypeScript harness

From the project directory:

```bash
uv sync
```

Install the harness dependencies when you want to run TypeScript checks or
benchmarks:

```bash
cd ts-harness
npm ci
```

## Reproduce the baseline pipeline

Run these commands from the project root, in order:

```bash
# Download the public source datasets
uv run python -m src.download_datasets

# Parse, filter, deduplicate, and create train/validation/test parquet files
uv run python -m src.prepare_data

# Create the separate 500-row REST/JSON evaluation set
uv run python -m src.rest_eval_gen

# Train the baseline RF, XGBoost, and MLP models and export ONNX
uv run python -m src.train_export

# Evaluate ONNX models and write JSON/Markdown reports
uv run python -m src.evaluate
```

Expected outputs include:

- `data/processed/{train,val,test}.parquet`
- `data/processed/dataset_stats.json`
- `data/rest_eval/rest_api_eval.jsonl`
- `artifacts/feature_spec.json`
- `artifacts/model_manifest.json`
- `artifacts/models/{rf,xgb,mlp}.onnx`
- `artifacts/reports/evaluation_report.{json,md}`

Actual row counts and metrics are written by the pipeline; they should be read
from the generated statistics and reports rather than inferred from design
notes.

## Reproduce the REST/JSON adaptation experiment

After preparing the offline data and generating the held-out REST evaluation
set, run from the project root:

```bash
# Generate separate adaptation train/validation data and check for leakage
uv run python -m src.rest_adapt_gen

# Train adapted models (REST adaptation rows are repeated 4 times by default)
uv run python -m src.adapt_train

# Compare baseline and adapted models on the same offline and REST test sets
uv run python -m src.evaluate_adapted
```

The generator defaults to 2,000 benign plus 2,000 attack requests for training,
and 500 benign plus 500 attack requests for validation. These are generation
settings, not measured dataset counts; check its output for the actual number
of deduplicated rows. The adaptation report is written under
`artifacts/reports/` and includes before/after metric deltas and attack-type
breakdowns.

## TypeScript parity and latency checks

The TypeScript harness uses the generated feature specification and ONNX models
from the baseline pipeline. From `ts-harness/`:

```bash
npm test
npm run typecheck
npm run parity
npm run bench
```

`npm run parity` compares the TypeScript feature extractor with committed
Python-generated fixtures. In the current test run, it passed for 50 edge
cases with a maximum feature-vector difference below `1e-5`. `npm run bench`
requires the baseline model and REST evaluation artifacts; it writes latency
measurements (including p50, p95, and p99) to `artifacts/reports/`.

## Tests

From the project root:

```bash
uv run pytest -q
```

The current Python test run passed **25 tests** using the project virtual
environment. From `ts-harness/`, run `npm test` to run the Vitest suite. Tests
validate parsing, feature extraction,
threshold logic, ONNX export/parity, report generation, and the TypeScript
feature mirror; they do not replace evaluation on the full downloaded datasets.

## Data, scope, and limitations

- CSIC 2010 and SR-BH 2020 are external datasets. Consult their original
  distribution terms and citations before redistribution or publication.
- The REST/JSON benchmark and adaptation sets are synthetic. They provide a
  controlled experiment, not a substitute for independently collected
  production traffic.
- This project is a research classifier, not a complete web application
  firewall or a guarantee that every injection will be detected. Results depend
  on the chosen data, labels, split, threshold, and runtime environment.
- Dataset files, model artifacts, reports, and plots are excluded from version
  control. Re-running the pipeline is necessary to reproduce final benchmark
  metrics in a fresh checkout.

## Dataset references

- **CSIC 2010 HTTP dataset:** public web-attack request corpus; source download
  locations are defined in `src/download_datasets.py`.
- **SR-BH 2020:** Harvard Dataverse, DOI
  [`10.7910/DVN/OGOIXX`](https://doi.org/10.7910/DVN/OGOIXX).

## Project notes

Detailed implementation plans and design rationale are available in
`docs/superpowers/specs/` and `docs/superpowers/plans/`. They describe intended
experiments and may contain preliminary figures; generated artifacts under
`artifacts/reports/` are the authoritative source for final benchmark results.
