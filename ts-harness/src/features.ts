import { readFileSync } from "node:fs";

export interface HttpRequestInput {
  method: string;
  path: string;
  query_string: string;
  body: string;
}

export interface FeatureSpec {
  tfidf_dim: number;
  dense_dim: number;
  total_features: number;
  ngram_range: [number, number];
  vocab: Record<string, number>;
  vocabMap: Map<string, number>;
  idf: number[];
  sql_pattern: string;
  xss_pattern: string;
  sqlRegex: RegExp;
  xssRegex: RegExp;
}

const PCT_RUN_RE = /(?:%[0-9a-fA-F]{2})+/g;
const SPECIAL_CHARS = new Set(["'", '"', ";", "<", ">", "=", "(", ")"]);

export function loadFeatureSpec(specPath: string): FeatureSpec {
  const raw = JSON.parse(readFileSync(specPath, "utf-8"));
  const vocabMap = new Map<string, number>();
  for (const [k, v] of Object.entries(raw.vocab as Record<string, number>)) {
    vocabMap.set(k, v);
  }
  return {
    tfidf_dim: Number(raw.tfidf_dim),
    dense_dim: Number(raw.dense_dim),
    total_features: Number(raw.total_features),
    ngram_range: [Number(raw.ngram_range[0]), Number(raw.ngram_range[1])],
    vocab: raw.vocab,
    vocabMap,
    idf: (raw.idf as number[]).map(Number),
    sql_pattern: String(raw.sql_pattern),
    xss_pattern: String(raw.xss_pattern),
    sqlRegex: new RegExp(String(raw.sql_pattern), "gi"),
    xssRegex: new RegExp(String(raw.xss_pattern), "gi"),
  };
}

export function safeUrlDecode(text: string, maxPasses = 2): string {
  let current = text;
  for (let pass = 0; pass < maxPasses; pass++) {
    const replacedPlus = current.replace(/\+/g, " ");
    const decoded = replacedPlus.replace(PCT_RUN_RE, (raw) => {
      try {
        return decodeURIComponent(raw);
      } catch {
        return raw;
      }
    });
    if (decoded === current) {
      break;
    }
    current = decoded;
  }
  return current;
}

function formatJsonLeaf(val: unknown): string {
  if (val === null || val === undefined) return "";
  if (typeof val === "boolean") return val ? "true" : "false";
  return String(val);
}

function walkJson(node: unknown, prefix: string, out: string[]): void {
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      const nextPrefix = prefix ? `${prefix}[${i}]` : `[${i}]`;
      walkJson(node[i], nextPrefix, out);
    }
  } else if (typeof node === "object" && node !== null) {
    const obj = node as Record<string, unknown>;
    for (const key of Object.keys(obj).sort()) {
      const nextPrefix = prefix ? `${prefix}.${key}` : key;
      walkJson(obj[key], nextPrefix, out);
    }
  } else {
    out.push(`${prefix}=${formatJsonLeaf(node)}`);
  }
}

export function flattenJsonBody(body: string): string | null {
  const stripped = body.trim();
  if (!stripped || (stripped[0] !== "{" && stripped[0] !== "[")) {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(stripped);
  } catch {
    return null;
  }
  if (typeof parsed !== "object" || parsed === null) {
    return null;
  }
  const pairs: string[] = [];
  walkJson(parsed, "", pairs);
  return pairs.join("&");
}

export function canonicalizeRequest(req: HttpRequestInput): string {
  const decodedQuery = safeUrlDecode(req.query_string || "", 2).trim();
  const rawBody = (req.body || "").trim();
  let normalizedBody = "";
  if (rawBody) {
    const flattened = flattenJsonBody(rawBody);
    normalizedBody = flattened !== null ? flattened : safeUrlDecode(rawBody, 2).trim();
  }
  const parts = [decodedQuery, normalizedBody].filter((p) => p.length > 0);
  if (parts.length > 0) {
    return parts.join("\n");
  }
  return safeUrlDecode(req.path || "", 2).trim();
}

export function extractFeatures(req: HttpRequestInput, spec: FeatureSpec): Float32Array {
  const out = new Float32Array(spec.total_features);
  const text = canonicalizeRequest(req);
  if (text.length === 0) {
    return out;
  }

  // 1. Char n-gram TF-IDF (0 .. tfidf_dim - 1)
  const lowered = text.toLowerCase();
  const lowerLen = lowered.length;
  const tfCounts = new Map<number, number>();
  const [nMin, nMax] = spec.ngram_range;
  for (let n = nMin; n <= nMax; n++) {
    if (lowerLen < n) continue;
    for (let i = 0; i <= lowerLen - n; i++) {
      const gram = lowered.slice(i, i + n);
      const col = spec.vocabMap.get(gram);
      if (col !== undefined) {
        tfCounts.set(col, (tfCounts.get(col) ?? 0) + 1);
      }
    }
  }
  if (tfCounts.size > 0) {
    const weights: Array<[number, number]> = [];
    let sqSum = 0.0;
    for (const [col, cnt] of tfCounts.entries()) {
      const w = (1.0 + Math.log(cnt)) * spec.idf[col];
      weights.push([col, w]);
      sqSum += w * w;
    }
    const norm = sqSum > 0.0 ? Math.sqrt(sqSum) : 1.0;
    for (const [col, w] of weights) {
      out[col] = w / norm;
    }
  }

  // 2. Dense lexical & statistical features (tfidf_dim .. tfidf_dim + 7)
  const trimmed = text.trim();
  if (!trimmed) {
    return out;
  }
  const tokens = trimmed.split(/\s+/);
  const chars = Array.from(text);
  const totalLength = chars.length;

  const charCounts = new Map<string, number>();
  let digitCount = 0;
  let specialCount = 0;
  for (const ch of chars) {
    charCounts.set(ch, (charCounts.get(ch) ?? 0) + 1);
    if (ch >= "0" && ch <= "9") digitCount++;
    if (SPECIAL_CHARS.has(ch)) specialCount++;
  }

  let shannonEntropy = 0.0;
  for (const cnt of charCounts.values()) {
    const p = cnt / totalLength;
    shannonEntropy -= p * Math.log2(p);
  }

  let maxTokenLength = 0;
  for (const tok of tokens) {
    const tokLen = Array.from(tok).length;
    if (tokLen > maxTokenLength) maxTokenLength = tokLen;
  }

  spec.sqlRegex.lastIndex = 0;
  spec.xssRegex.lastIndex = 0;
  const sqlMatches = text.match(spec.sqlRegex);
  const xssMatches = text.match(spec.xssRegex);
  const sqlKwCount = sqlMatches ? sqlMatches.length : 0;
  const xssKwCount = xssMatches ? xssMatches.length : 0;
  const kwDensity = (sqlKwCount + xssKwCount) / Math.max(tokens.length, 1);

  const base = spec.tfidf_dim;
  out[base + 0] = shannonEntropy;
  out[base + 1] = totalLength;
  out[base + 2] = maxTokenLength;
  out[base + 3] = digitCount / totalLength;
  out[base + 4] = specialCount / totalLength;
  out[base + 5] = sqlKwCount;
  out[base + 6] = xssKwCount;
  out[base + 7] = kwDensity;

  return out;
}
