import re
from pathlib import Path

import numpy as np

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
    dense = compute_dense_features(
        "",
        re.compile(SQL_KEYWORD_PATTERN, re.IGNORECASE),
        re.compile(XSS_KEYWORD_PATTERN, re.IGNORECASE),
    )
    assert dense.dtype == np.float32
    assert dense.shape == (8,)
    assert np.all(dense == 0.0)


def test_sql_word_boundaries_ignore_order_and_android() -> None:
    dense = compute_dense_features(
        "product=android order status",
        re.compile(SQL_KEYWORD_PATTERN, re.IGNORECASE),
        re.compile(XSS_KEYWORD_PATTERN, re.IGNORECASE),
    )
    assert dense[5] == 0.0


def test_fit_transform_save_load_roundtrip(tmp_path: Path) -> None:
    texts = [
        "username=alice&role=member",
        "id=1' UNION SELECT password FROM users--",
        "q=<svg onload=alert(1)>",
    ]
    ext = FeatureExtractor(max_features=1000).fit(texts)
    x1 = ext.transform(texts)
    assert x1.shape == (3, 1008)
    assert x1.dtype == np.float32

    spec_path = tmp_path / "feature_spec.json"
    ext.save_spec(spec_path)
    ext2 = FeatureExtractor.load_spec(spec_path)
    x2 = ext2.transform(texts)
    assert np.allclose(x1.toarray(), x2.toarray(), atol=1e-6)
