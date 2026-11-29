from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import XSS_KEYWORD_PATTERN, canonicalize_request, safe_url_decode

_REQ_LINE_RE = re.compile(r"^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+(\S+)\s+HTTP/1\.[01]\s*$")
_XSS_FALLBACK_RE = re.compile(XSS_KEYWORD_PATTERN, re.IGNORECASE)


def _split_raw_url(raw_url: str) -> tuple[str, str]:
    """Split URL into (path, query_string) without stripping unencoded '#' fragments."""
    s = (raw_url or "").strip()
    if s.startswith(("http://", "https://")):
        scheme_end = s.find("://") + 3
        slash_idx = s.find("/", scheme_end)
        s = s[slash_idx:] if slash_idx != -1 else "/"
    path_part, sep, query_part = s.partition("?")
    return (path_part or "/"), (query_part if sep else "")


def parse_csic_file(path: Path, label: int) -> list[dict]:
    """Parse a raw CSIC 2010 HTTP dump file into unified request records."""
    text = path.read_text(encoding="latin-1")
    lines = text.splitlines()
    records: list[dict] = []

    i = 0
    n = len(lines)
    while i < n:
        match = _REQ_LINE_RE.match(lines[i].strip())
        if not match:
            i += 1
            continue
        method = match.group(1)
        raw_url = match.group(2)
        req_path, query_string = _split_raw_url(raw_url)

        i += 1
        # Advance past headers until first blank line
        while i < n and lines[i].strip() != "":
            i += 1
        # Advance past blank separator line(s)
        while i < n and lines[i].strip() == "":
            i += 1

        body_lines: list[str] = []
        while i < n and not _REQ_LINE_RE.match(lines[i].strip()):
            if lines[i].strip() != "":
                body_lines.append(lines[i])
            i += 1
        body = "\n".join(body_lines).strip()

        records.append(
            {
                "method": method,
                "path": req_path,
                "query_string": query_string,
                "body": body,
                "label": int(label),
                "source": "csic2010",
            }
        )
    return records


def _extract_srbh_request_parts(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {c.lower().strip(): c for c in df.columns}

    def pick(*candidates: str) -> pd.Series:
        for cand in candidates:
            if cand in col_map:
                return df[col_map[cand]].fillna("").astype(str)
        return pd.Series([""] * len(df), index=df.index, dtype=str)

    method = pick("method", "request_method", "http_method", "request_http_method").replace("", "GET")
    raw_url = pick("url", "uri", "request_url", "request_http_request", "path")
    explicit_query = pick("query_string", "query", "args")
    body = pick("body", "request_body", "post_data", "payload", "data")

    paths: list[str] = []
    queries: list[str] = []
    for u, q in zip(raw_url.tolist(), explicit_query.tolist()):
        if "?" in u and not q:
            req_path, req_query = _split_raw_url(u)
            paths.append(req_path)
            queries.append(req_query)
        else:
            req_path, _ = _split_raw_url(u)
            paths.append(req_path if u else "/")
            queries.append(q)

    return pd.DataFrame(
        {
            "method": method.values,
            "path": paths,
            "query_string": queries,
            "body": body.values,
        },
        index=df.index,
    )


def filter_srbh_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter SR-BH 2020 rows strictly to Normal (0) vs SQLi/XSS (1)."""
    total_raw = len(df)
    lower_cols = {c.lower().strip(): c for c in df.columns}
    req_df = _extract_srbh_request_parts(df)

    label_col = None
    for cand in ("capec_labels", "capec", "label", "labels", "attack_type", "category"):
        if cand in lower_cols:
            label_col = lower_cols[cand]
            break

    labels_out: list[int] = []
    keep_mask: list[bool] = []
    dropped_non_sqli_xss = 0

    if label_col is not None:
        raw_labels = df[label_col].fillna("").astype(str).tolist()
        for lbl in raw_labels:
            low = lbl.lower()
            has_sqli = "sql" in low
            has_xss = "xss" in low or "cross-site scripting" in low or "cross site scripting" in low
            is_normal = "normal" in low or low.strip() in {"0", "benign", "000 - normal"}
            if has_sqli or has_xss:
                keep_mask.append(True)
                labels_out.append(1)
            elif is_normal:
                keep_mask.append(True)
                labels_out.append(0)
            else:
                keep_mask.append(False)
                dropped_non_sqli_xss += 1
    else:
        # Multi-label one-hot CAPEC column fallback (e.g., "000 - Normal", "66 - SQL Injection", etc.)
        normal_cols = [c for c in df.columns if "normal" in c.lower()]
        sqli_xss_cols = [
            c
            for c in df.columns
            if any(k in c.lower() for k in ("sql", "xss", "cross-site scripting", "cross site scripting"))
        ]
        code_inj_cols = [c for c in df.columns if "code injection" in c.lower() or c.strip().startswith("242")]
        if not normal_cols and not sqli_xss_cols and not code_inj_cols:
            raise ValueError(f"Could not locate CAPEC label column(s) in SR-BH dataframe: {list(df.columns)}")

        is_atk_arr = (
            df[sqli_xss_cols].fillna(0).astype(float).sum(axis=1) > 0 if sqli_xss_cols else pd.Series(False, index=df.index)
        )
        if code_inj_cols:
            is_code_inj = df[code_inj_cols].fillna(0).astype(float).sum(axis=1) > 0
            decoded_texts = [
                safe_url_decode(f"{q} {p} {b}", max_passes=2)
                for q, p, b in zip(req_df["query_string"], req_df["path"], req_df["body"])
            ]
            is_xss_payload = pd.Series(
                [bool(_XSS_FALLBACK_RE.search(t)) for t in decoded_texts],
                index=df.index,
            )
            is_atk_arr = is_atk_arr | (is_code_inj & is_xss_payload)

        is_norm_arr = (
            df[normal_cols].fillna(0).astype(float).sum(axis=1) > 0 if normal_cols else pd.Series(False, index=df.index)
        )
        for atk, norm in zip(is_atk_arr.tolist(), is_norm_arr.tolist()):
            if atk:
                keep_mask.append(True)
                labels_out.append(1)
            elif norm:
                keep_mask.append(True)
                labels_out.append(0)
            else:
                keep_mask.append(False)
                dropped_non_sqli_xss += 1

    filtered = req_df.loc[keep_mask].copy()
    filtered["label"] = labels_out
    filtered["source"] = "srbh2020"
    stats = {
        "raw_rows": total_raw,
        "kept_rows": len(filtered),
        "dropped_non_sqli_xss": dropped_non_sqli_xss,
    }
    return filtered.reset_index(drop=True), stats


def deduplicate_and_split(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Canonicalize, remove conflicting & exact duplicates, and stratified 70/15/15 split."""
    work = df.copy()
    work["canonical_text"] = [
        canonicalize_request(m, p, q, b)
        for m, p, q, b in zip(work["method"], work["path"], work["query_string"], work["body"])
    ]
    before_empty_drop = len(work)
    work = work[work["canonical_text"].str.len() > 0].copy()
    dropped_empty = before_empty_drop - len(work)

    # Drop canonical strings that carry conflicting labels across sources
    label_nunique = work.groupby("canonical_text")["label"].nunique()
    conflicting = set(label_nunique[label_nunique > 1].index)
    work = work[~work["canonical_text"].isin(conflicting)].copy()

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["canonical_text"], keep="first").reset_index(drop=True)
    dropped_exact_duplicates = before_dedup - len(work)

    train_df, temp_df = train_test_split(
        work, test_size=0.30, stratify=work["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )

    def split_summary(sub: pd.DataFrame) -> dict:
        n_pos = int((sub["label"] == 1).sum())
        n_neg = int((sub["label"] == 0).sum())
        return {
            "total": len(sub),
            "normal": n_neg,
            "attack": n_pos,
            "imbalance_ratio_neg_per_pos": round(n_neg / max(n_pos, 1), 3),
        }

    stats = {
        "input_rows": len(df),
        "dropped_empty": int(dropped_empty),
        "dropped_conflicting_duplicates": int(len(conflicting)),
        "dropped_exact_duplicates": int(dropped_exact_duplicates),
        "deduplicated_total": len(work),
        "splits": {
            "train": split_summary(train_df),
            "val": split_summary(val_df),
            "test": split_summary(test_df),
        },
        "sources": work["source"].value_counts().to_dict(),
    }
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        stats,
    )


def load_srbh_raw(srbh_dir: Path) -> tuple[pd.DataFrame, dict]:
    csv_files = sorted(srbh_dir.glob("*.csv")) + sorted(srbh_dir.glob("*.tab"))
    if not csv_files:
        raise FileNotFoundError(f"No SR-BH 2020 files found in {srbh_dir}")
    # Pick the largest tabular file if multiple exist
    target = max(csv_files, key=lambda p: p.stat().st_size)
    sep = "\t" if target.suffix.lower() == ".tab" else ","
    header_cols = pd.read_csv(target, sep=sep, nrows=0).columns.tolist()
    skip_tokens = (
        "response_",
        "user_agent",
        "referer",
        "cookie",
        "accept",
        "connection",
        "origin",
        "host",
        "protocol",
        "do_not_track",
        "content_type",
        "timestamp",
        "src_",
        "dst_",
    )
    keep_cols = [
        c
        for c in header_cols
        if not any(tok in c.lower() for tok in skip_tokens)
    ]
    raw_df = pd.read_csv(target, sep=sep, usecols=keep_cols or None, low_memory=False)
    return filter_srbh_dataframe(raw_df)


def main() -> None:
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    csic_dir = raw_dir / "csic2010"
    csic_records = (
        parse_csic_file(csic_dir / "normalTrafficTraining.txt", label=0)
        + parse_csic_file(csic_dir / "normalTrafficTest.txt", label=0)
        + parse_csic_file(csic_dir / "anomalousTrafficTest.txt", label=1)
    )
    csic_df = pd.DataFrame(csic_records)

    srbh_df, srbh_stats = load_srbh_raw(raw_dir / "srbh2020")
    combined = pd.concat([csic_df, srbh_df], ignore_index=True)

    train_df, val_df, test_df, split_stats = deduplicate_and_split(combined, seed=42)
    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    full_stats = {
        "csic2010_raw_rows": len(csic_df),
        "srbh2020": srbh_stats,
        "unified": split_stats,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(full_stats, indent=2), encoding="utf-8")
    print(json.dumps(full_stats, indent=2))


if __name__ == "__main__":
    main()
