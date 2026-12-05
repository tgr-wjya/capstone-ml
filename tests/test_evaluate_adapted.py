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
