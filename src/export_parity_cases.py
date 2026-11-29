from __future__ import annotations

import json
from pathlib import Path

from src.features import FeatureExtractor, canonicalize_request


def build_parity_requests() -> list[dict[str, str]]:
    """Return 50 deterministic edge-case and realistic requests for cross-runtime parity."""
    cases: list[dict[str, str]] = [
        {"method": "GET", "path": "/", "query_string": "", "body": ""},
        {"method": "GET", "path": "/health", "query_string": "   ", "body": "   "},
        {"method": "GET", "path": "/search", "query_string": "q=%ZZbad%2", "body": ""},
        {"method": "GET", "path": "/item", "query_string": "id=%2527%2520OR%25201%253D1", "body": ""},
        {"method": "GET", "path": "/item", "query_string": "x=%252527", "body": ""},
        {"method": "GET", "path": "/products", "query_string": "q=android+order+status&page=1", "body": ""},
        {"method": "POST", "path": "/api/v1/comment", "query_string": "", "body": '{"z": true, "a": null, "nested": {"msg": "\\u003cscript\\u003ealert(1)\\u003c/script\\u003e", "n": 42}}'},
        {"method": "POST", "path": "/api/v1/empty", "query_string": "", "body": "{}"},
        {"method": "POST", "path": "/api/v1/arr", "query_string": "", "body": '[1, 2.0, 3.5, false, null, "ok"]'},
        {"method": "POST", "path": "/api/v1/badjson", "query_string": "a=1", "body": "{not valid json%20%27"},
        {"method": "POST", "path": "/api/v1/utf8", "query_string": "name=Caf%C3%A9+%26+Tea", "body": '{"note": "Harga: Rp 50.000 (net)"}'},
        {"method": "POST", "path": "/api/v1/badutf8", "query_string": "raw=%FF%FE%27", "body": ""},
        {"method": "POST", "path": "/api/v1/sqli1", "query_string": "", "body": '{"username": "admin\'--", "password": "x"}'},
        {"method": "POST", "path": "/api/v1/sqli2", "query_string": "", "body": '{"q": "1\'/**/UN/**/ION/**/SE/**/LECT/**/1,2--"}'},
        {"method": "POST", "path": "/api/v1/xss1", "query_string": "", "body": '{"bio": "<img src=x onerror=alert(document.cookie)>"}'},
        {"method": "POST", "path": "/api/v1/xss2", "query_string": "", "body": '{"url": "javascript:eval(atob(\'YWxlcnQoMSk=\'))"}'},
        {"method": "GET", "path": "/api/v1/orders", "query_string": "id=1%27+AND+SLEEP%285%29--", "body": ""},
        {"method": "GET", "path": "/api/v1/users", "query_string": "filter=role%3D%22admin%22%3B+DROP+TABLE+users%3B--", "body": ""},
        {"method": "PUT", "path": "/api/v1/profile", "query_string": "v=2", "body": '{"links": ["https://a.example?x=1", "https://b.example"], "count": 0}'},
        {"method": "DELETE", "path": "/api/v1/sessions/abc-123", "query_string": "", "body": ""},
    ]
    for idx in range(30):
        if idx % 3 == 0:
            cases.append(
                {
                    "method": "POST",
                    "path": f"/api/v1/orders/{idx}",
                    "query_string": f"dry_run={'true' if idx % 2 == 0 else 'false'}",
                    "body": json.dumps({"order_id": idx, "tags": ["order", "android", f"t{idx}"]}),
                }
            )
        elif idx % 3 == 1:
            cases.append(
                {
                    "method": "GET",
                    "path": "/api/v1/search",
                    "query_string": f"q=1%27+OR+%27{idx}%27%3D%27{idx}&limit=10",
                    "body": "",
                }
            )
        else:
            cases.append(
                {
                    "method": "POST",
                    "path": "/api/v1/feedback",
                    "query_string": "",
                    "body": f'{{"msg": "\\u003csvg onload=prompt({idx})\\u003e", "score": {idx}.0}}',
                }
            )
    assert len(cases) == 50
    return cases


def main() -> None:
    fixtures_dir = Path("tests/fixtures")
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    spec_out = fixtures_dir / "parity_spec.json"
    cases_out = fixtures_dir / "parity_cases.json"

    requests_list = build_parity_requests()
    canonical_texts = [
        canonicalize_request(r["method"], r["path"], r["query_string"], r["body"])
        for r in requests_list
    ]
    extractor = FeatureExtractor(max_features=1000).fit(canonical_texts)
    extractor.save_spec(spec_out)
    matrix = extractor.transform(canonical_texts).toarray()

    payload = [
        {
            "request": req,
            "canonical_text": text,
            "expected": [float(v) for v in matrix[i].tolist()],
        }
        for i, (req, text) in enumerate(zip(requests_list, canonical_texts))
    ]
    cases_out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Exported self-contained parity spec ({spec_out}) and {len(payload)} cases ({cases_out})")


if __name__ == "__main__":
    main()
