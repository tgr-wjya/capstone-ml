from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

TFIDF_DIM = 1000
DENSE_DIM = 8
TOTAL_FEATURES = TFIDF_DIM + DENSE_DIM

SQL_KEYWORD_PATTERN = (
    r"\b(?:select|union|insert|update|delete|drop|sleep|benchmark|where|having|waitfor|exec|or|and)\b"
)
XSS_KEYWORD_PATTERN = (
    r"<script|onerror|onload|alert\(|prompt\(|confirm\(|javascript:|eval\(|document\.cookie|<svg|<iframe"
)

_SPECIAL_CHARS = frozenset({"'", '"', ";", "<", ">", "=", "(", ")"})
_PCT_RUN_RE = re.compile(r"(?:%[0-9a-fA-F]{2})+")


def _decode_pct_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    hex_str = raw.replace("%", "")
    try:
        return bytes.fromhex(hex_str).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return raw


def safe_url_decode(text: str, max_passes: int = 2) -> str:
    """Iteratively decode '+' and valid UTF-8 '%XX' sequences without raising on malformed escapes."""
    current = text
    for _ in range(max_passes):
        replaced_plus = current.replace("+", " ")
        decoded = _PCT_RUN_RE.sub(_decode_pct_match, replaced_plus)
        if decoded == current:
            break
        current = decoded
    return current


def _format_json_leaf(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _walk_json(node: Any, prefix: str, out: list[str]) -> None:
    if isinstance(node, dict):
        for key in sorted(node.keys()):
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _walk_json(node[key], next_prefix, out)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            next_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            _walk_json(item, next_prefix, out)
    else:
        out.append(f"{prefix}={_format_json_leaf(node)}")


def flatten_json_body(body: str) -> str | None:
    """Flatten JSON object/array leaves in sorted-key order, or return None if not JSON container."""
    stripped = body.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    pairs: list[str] = []
    _walk_json(parsed, "", pairs)
    return "&".join(pairs)


def canonicalize_request(method: str, path: str, query_string: str, body: str) -> str:
    """Build deterministic canonical text from query string and normalized/JSON body."""
    del method  # preserved in signature for uniform contract across pipeline stages
    decoded_query = safe_url_decode(query_string or "", max_passes=2).strip()
    raw_body = (body or "").strip()
    if raw_body:
        flattened = flatten_json_body(raw_body)
        normalized_body = flattened if flattened is not None else safe_url_decode(raw_body, max_passes=2).strip()
    else:
        normalized_body = ""

    parts = [p for p in (decoded_query, normalized_body) if p]
    if parts:
        return "\n".join(parts)
    return safe_url_decode(path or "", max_passes=2).strip()


def compute_dense_features(
    text: str,
    sql_regex: re.Pattern[str],
    xss_regex: re.Pattern[str],
) -> np.ndarray:
    """Compute the 8 deterministic lexical/statistical features as float32."""
    if not text or not text.strip():
        if not text:
            return np.zeros(DENSE_DIM, dtype=np.float32)

    total_length = len(text)
    if total_length == 0:
        return np.zeros(DENSE_DIM, dtype=np.float32)

    counts = Counter(text)
    shannon_entropy = -sum(
        (cnt / total_length) * math.log2(cnt / total_length) for cnt in counts.values()
    )

    tokens = [tok for tok in re.split(r"\s+", text.strip()) if tok]
    if not tokens:
        return np.zeros(DENSE_DIM, dtype=np.float32)

    max_token_length = max(len(tok) for tok in tokens)
    digit_count = sum(1 for ch in text if "0" <= ch <= "9")
    digit_ratio = digit_count / total_length
    special_count = sum(1 for ch in text if ch in _SPECIAL_CHARS)
    special_char_ratio = special_count / total_length

    sql_kw_count = len(sql_regex.findall(text))
    xss_kw_count = len(xss_regex.findall(text))
    kw_density = (sql_kw_count + xss_kw_count) / max(len(tokens), 1)

    return np.array(
        [
            shannon_entropy,
            float(total_length),
            float(max_token_length),
            digit_ratio,
            special_char_ratio,
            float(sql_kw_count),
            float(xss_kw_count),
            kw_density,
        ],
        dtype=np.float32,
    )


@dataclass(frozen=True)
class FeatureSpec:
    vocab: dict[str, int]
    idf: list[float]
    ngram_range: tuple[int, int]
    tfidf_dim: int
    sql_pattern: str
    xss_pattern: str


class FeatureExtractor:
    """Deterministic 1,008-dim sparse float32 feature extractor backed by feature_spec.json."""

    def __init__(
        self,
        max_features: int = TFIDF_DIM,
        ngram_range: tuple[int, int] = (2, 4),
        sql_pattern: str = SQL_KEYWORD_PATTERN,
        xss_pattern: str = XSS_KEYWORD_PATTERN,
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sql_pattern = sql_pattern
        self.xss_pattern = xss_pattern
        self._sql_regex = re.compile(sql_pattern, re.IGNORECASE)
        self._xss_regex = re.compile(xss_pattern, re.IGNORECASE)
        self._spec: FeatureSpec | None = None
        self._vectorizer: TfidfVectorizer | None = None

    def fit(self, texts: Sequence[str]) -> FeatureExtractor:
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            lowercase=True,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        vec.fit(texts)
        vocab = {str(k): int(v) for k, v in vec.vocabulary_.items()}
        idf = [float(x) for x in vec.idf_.tolist()]
        self._spec = FeatureSpec(
            vocab=vocab,
            idf=idf,
            ngram_range=self.ngram_range,
            tfidf_dim=self.max_features,
            sql_pattern=self.sql_pattern,
            xss_pattern=self.xss_pattern,
        )
        self._vectorizer = vec
        return self

    def _transform_tfidf(self, texts: Sequence[str]) -> csr_matrix:
        if self._spec is None:
            raise RuntimeError("FeatureExtractor must be fitted or loaded before transform().")
        if self._vectorizer is not None:
            mat = self._vectorizer.transform(texts)
        else:
            spec = self._spec
            vocab = spec.vocab
            idf = np.asarray(spec.idf, dtype=np.float64)
            n_min, n_max = spec.ngram_range
            rows: list[int] = []
            cols: list[int] = []
            data: list[float] = []
            for row_idx, raw in enumerate(texts):
                lowered = raw.lower()
                length = len(lowered)
                tf_counts: dict[int, int] = {}
                for n in range(n_min, n_max + 1):
                    if length < n:
                        continue
                    for i in range(length - n + 1):
                        gram = lowered[i : i + n]
                        col_idx = vocab.get(gram)
                        if col_idx is not None:
                            tf_counts[col_idx] = tf_counts.get(col_idx, 0) + 1
                if not tf_counts:
                    continue
                weights: list[tuple[int, float]] = []
                sq_sum = 0.0
                for col_idx, cnt in tf_counts.items():
                    w = (1.0 + math.log(cnt)) * idf[col_idx]
                    weights.append((col_idx, w))
                    sq_sum += w * w
                norm = math.sqrt(sq_sum) if sq_sum > 0.0 else 1.0
                for col_idx, w in weights:
                    rows.append(row_idx)
                    cols.append(col_idx)
                    data.append(float(np.float32(w / norm)))
            mat = csr_matrix(
                (np.asarray(data, dtype=np.float32), (rows, cols)),
                shape=(len(texts), spec.tfidf_dim),
                dtype=np.float32,
            )

        if mat.shape[1] < self._spec.tfidf_dim:
            mat = csr_matrix(
                (mat.data.astype(np.float32, copy=False), mat.indices, mat.indptr),
                shape=(mat.shape[0], self._spec.tfidf_dim),
                dtype=np.float32,
            )
        return mat.astype(np.float32, copy=False)

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        if self._spec is None:
            raise RuntimeError("FeatureExtractor must be fitted or loaded before transform().")
        tfidf_csr = self._transform_tfidf(texts)
        dense_rows = np.vstack(
            [compute_dense_features(t, self._sql_regex, self._xss_regex) for t in texts]
        ) if texts else np.zeros((0, DENSE_DIM), dtype=np.float32)
        dense_csr = csr_matrix(dense_rows, dtype=np.float32)
        return hstack([tfidf_csr, dense_csr], format="csr", dtype=np.float32)

    def save_spec(self, path: Path) -> None:
        if self._spec is None:
            raise RuntimeError("Cannot save spec before fit().")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tfidf_dim": self._spec.tfidf_dim,
            "dense_dim": DENSE_DIM,
            "total_features": self._spec.tfidf_dim + DENSE_DIM,
            "ngram_range": list(self._spec.ngram_range),
            "vocab": self._spec.vocab,
            "idf": self._spec.idf,
            "sql_pattern": self._spec.sql_pattern,
            "xss_pattern": self._spec.xss_pattern,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_spec(cls, path: Path) -> FeatureExtractor:
        payload = json.loads(path.read_text(encoding="utf-8"))
        spec = FeatureSpec(
            vocab={str(k): int(v) for k, v in payload["vocab"].items()},
            idf=[float(x) for x in payload["idf"]],
            ngram_range=(int(payload["ngram_range"][0]), int(payload["ngram_range"][1])),
            tfidf_dim=int(payload["tfidf_dim"]),
            sql_pattern=str(payload["sql_pattern"]),
            xss_pattern=str(payload["xss_pattern"]),
        )
        inst = cls(
            max_features=spec.tfidf_dim,
            ngram_range=spec.ngram_range,
            sql_pattern=spec.sql_pattern,
            xss_pattern=spec.xss_pattern,
        )
        inst._spec = spec
        return inst
