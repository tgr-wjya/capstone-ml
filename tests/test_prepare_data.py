from pathlib import Path

import pandas as pd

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
    df = pd.DataFrame(
        [
            {"method": "GET", "path": "/a", "query_string": "x=1", "body": "", "capec_labels": "Normal"},
            {"method": "GET", "path": "/b", "query_string": "id=1'", "body": "", "capec_labels": "SQL Injection"},
            {"method": "POST", "path": "/c", "query_string": "", "body": "<script>alert(1)</script>", "capec_labels": "XSS"},
            {"method": "GET", "path": "/d", "query_string": "f=../../etc/passwd", "body": "", "capec_labels": "Path Traversal"},
        ]
    )
    filtered, stats = filter_srbh_dataframe(df)
    assert len(filtered) == 3
    assert list(filtered["label"]) == [0, 1, 1]
    assert stats["dropped_non_sqli_xss"] == 1


def test_dedup_prevents_leakage_and_drops_conflicting_labels() -> None:
    rows = (
        [
            {"method": "GET", "path": "/a", "query_string": "id=1", "body": "", "label": 0, "source": "csic2010"},
            {"method": "GET", "path": "/a", "query_string": "id=1", "body": "", "label": 0, "source": "csic2010"},
            {"method": "GET", "path": "/b", "query_string": "x=bad", "body": "", "label": 0, "source": "csic2010"},
            {"method": "GET", "path": "/b", "query_string": "x=bad", "body": "", "label": 1, "source": "srbh2020"},
        ]
        + [
            {"method": "GET", "path": f"/n{i}", "query_string": f"k={i}", "body": "", "label": 0, "source": "csic2010"}
            for i in range(18)
        ]
        + [
            {"method": "GET", "path": f"/atk{i}", "query_string": f"id={i}' OR 1=1", "body": "", "label": 1, "source": "srbh2020"}
            for i in range(10)
        ]
    )
    tr, va, te, stats = deduplicate_and_split(pd.DataFrame(rows), seed=42)
    assert stats["dropped_conflicting_duplicates"] == 1
    assert set(tr["canonical_text"]).isdisjoint(set(va["canonical_text"]))
    assert set(tr["canonical_text"]).isdisjoint(set(te["canonical_text"]))


def test_filter_srbh_onehot_multilabel_and_url_encoded_xss() -> None:
    df = pd.DataFrame(
        [
            {
                "request_http_method": "GET",
                "request_http_request": "/home",
                "request_body": "",
                "000 - Normal": 1,
                "66 - SQL Injection": 0,
                "242 - Code Injection": 0,
                "126 - Path Traversal": 0,
            },
            {
                "request_http_method": "GET",
                "request_http_request": "/item?id=1%20UNION%20SELECT%201",
                "request_body": "",
                "000 - Normal": 0,
                "66 - SQL Injection": 1,
                "242 - Code Injection": 0,
                "126 - Path Traversal": 0,
            },
            {
                "request_http_method": "GET",
                "request_http_request": "/?q=%3Cscript%3Ealert(1)%3C/script%3E",
                "request_body": "",
                "000 - Normal": 0,
                "66 - SQL Injection": 0,
                "242 - Code Injection": 1,
                "126 - Path Traversal": 0,
            },
            {
                "request_http_method": "POST",
                "request_http_request": "/profile",
                "request_body": "x=document.cookie",
                "000 - Normal": 0,
                "66 - SQL Injection": 0,
                "242 - Code Injection": 1,
                "126 - Path Traversal": 0,
            },
            {
                "request_http_method": "POST",
                "request_http_request": "/eval.php",
                "request_body": "<?php system('id'); ?>",
                "000 - Normal": 0,
                "66 - SQL Injection": 0,
                "242 - Code Injection": 1,
                "126 - Path Traversal": 0,
            },
        ]
    )
    filtered, stats = filter_srbh_dataframe(df)
    assert len(filtered) == 4
    assert list(filtered["label"]) == [0, 1, 1, 1]
    assert stats["dropped_non_sqli_xss"] == 1


def test_parse_preserves_unencoded_hash_fragment(tmp_path: Path) -> None:
    sample = (
        "GET http://localhost:8080/api/items?id=1'/*!50000OR*/1=1# HTTP/1.1\n"
        "Host: localhost:8080\n\n"
    )
    p = tmp_path / "hash.txt"
    p.write_text(sample, encoding="utf-8")
    rows = parse_csic_file(p, label=1)
    assert len(rows) == 1
    assert rows[0]["path"] == "/api/items"
    assert rows[0]["query_string"] == "id=1'/*!50000OR*/1=1#"
