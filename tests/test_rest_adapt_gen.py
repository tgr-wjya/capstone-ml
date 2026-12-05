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
