import json
from pathlib import Path

from src.plot_reports import generate_all_figures


def test_generate_all_figures_creates_five_pngs(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    figures_dir = tmp_path / "figures"
    reports_dir.mkdir(parents=True)

    def _m(acc: float, f1: float, fpr: float, tp: int = 10, fp: int = 1, tn: int = 9, fn: int = 0) -> dict:
        return {
            "accuracy": acc,
            "precision": 0.9,
            "recall": 0.9,
            "f1": f1,
            "roc_auc": 0.95,
            "fpr": fpr,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    eval_payload = {
        "benign_feature_shift": {
            "offline_benign": {
                k: {"mean": 1.0, "median": 1.0, "p95": 2.0}
                for k in (
                    "shannon_entropy",
                    "total_length",
                    "max_token_length",
                    "digit_ratio",
                    "special_char_ratio",
                    "sql_kw_count",
                    "xss_kw_count",
                    "kw_density",
                )
            },
            "rest_benign": {
                k: {"mean": 2.0, "median": 2.0, "p95": 3.0}
                for k in (
                    "shannon_entropy",
                    "total_length",
                    "max_token_length",
                    "digit_ratio",
                    "special_char_ratio",
                    "sql_kw_count",
                    "xss_kw_count",
                    "kw_density",
                )
            },
        },
        "models": {
            m: {
                "calibrated_threshold": 0.5,
                "val_unweighted_05": {"f1": 0.97, "roc_auc": 0.99, "fpr": 0.02},
                "val_balanced_05": {"f1": 0.96, "roc_auc": 0.99, "fpr": 0.015},
                "val_balanced_calibrated": {"f1": 0.965, "roc_auc": 0.99, "fpr": 0.01},
                "offline_test": {"calibrated": _m(0.97, 0.97, 0.01)},
                "rest_eval": {"calibrated": _m(0.60, 0.70, 0.75)},
            }
            for m in ("rf", "xgb", "mlp")
        },
    }
    lat_payload = {
        "runtime": "node v24.20.0",
        "benchmarks": [
            {
                "model": m,
                "extract_p50_ms": 0.05,
                "infer_p50_ms": 0.10,
                "total_p50_ms": 0.15,
                "total_p95_ms": 0.30,
                "total_p99_ms": 0.50,
            }
            for m in ("rf", "xgb", "mlp")
        ],
    }

    (reports_dir / "evaluation_report.json").write_text(json.dumps(eval_payload), encoding="utf-8")
    (reports_dir / "latency_report.json").write_text(json.dumps(lat_payload), encoding="utf-8")
    (reports_dir / "latency_report_bun.json").write_text(json.dumps(lat_payload), encoding="utf-8")

    outputs = generate_all_figures(reports_dir, figures_dir)
    assert len(outputs) == 5
    for p in outputs:
        assert p.exists()
        assert p.stat().st_size > 0
