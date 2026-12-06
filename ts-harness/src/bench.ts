import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import * as ort from "onnxruntime-node";
import { extractFeatures, loadFeatureSpec, type HttpRequestInput } from "./features.js";

function percentile(sorted: number[], p: number): number {
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

function mb(bytes: number): number {
  return Number((bytes / (1024 * 1024)).toFixed(2));
}

function detectRuntime(): string {
  const bunGlobal = (globalThis as { Bun?: { version: string } }).Bun;
  if (bunGlobal?.version) {
    return `bun v${bunGlobal.version}`;
  }
  return `node ${process.version}`;
}

function parseOutFilename(argv: string[]): string {
  const idx = argv.indexOf("--out");
  if (idx !== -1 && idx + 1 < argv.length) {
    return argv[idx + 1];
  }
  return "latency_report.json";
}

async function benchModel(
  modelName: string,
  onnxPath: string,
  requests: HttpRequestInput[],
  spec: ReturnType<typeof loadFeatureSpec>,
  warmup = 100,
  iters = 1000
) {
  const memBefore = process.memoryUsage();
  const session = await ort.InferenceSession.create(onnxPath, {
    executionProviders: ["cpu"],
  });
  const memAfterLoad = process.memoryUsage();

  for (let i = 0; i < warmup; i++) {
    const req = requests[i % requests.length];
    const vec = extractFeatures(req, spec);
    const tensor = new ort.Tensor("float32", vec, [1, spec.total_features]);
    await session.run({ features: tensor });
  }

  const extractTimes: number[] = [];
  const inferTimes: number[] = [];
  const totalTimes: number[] = [];

  for (let i = 0; i < iters; i++) {
    const req = requests[i % requests.length];
    const t0 = performance.now();
    const vec = extractFeatures(req, spec);
    const t1 = performance.now();
    const tensor = new ort.Tensor("float32", vec, [1, spec.total_features]);
    await session.run({ features: tensor });
    const t2 = performance.now();

    extractTimes.push(t1 - t0);
    inferTimes.push(t2 - t1);
    totalTimes.push(t2 - t0);
  }

  const memAfterBench = process.memoryUsage();
  const releasable = session as unknown as { release?: () => Promise<void> };
  if (typeof releasable.release === "function") {
    await releasable.release();
  }

  const sortedTotal = [...totalTimes].sort((a, b) => a - b);
  const sortedExtract = [...extractTimes].sort((a, b) => a - b);
  const sortedInfer = [...inferTimes].sort((a, b) => a - b);
  const meanTotal = totalTimes.reduce((a, b) => a + b, 0) / totalTimes.length;

  return {
    model: modelName,
    iterations: iters,
    extract_p50_ms: Number(percentile(sortedExtract, 50).toFixed(4)),
    infer_p50_ms: Number(percentile(sortedInfer, 50).toFixed(4)),
    total_mean_ms: Number(meanTotal.toFixed(4)),
    total_min_ms: Number(sortedTotal[0].toFixed(4)),
    total_p50_ms: Number(percentile(sortedTotal, 50).toFixed(4)),
    total_p95_ms: Number(percentile(sortedTotal, 95).toFixed(4)),
    total_p99_ms: Number(percentile(sortedTotal, 99).toFixed(4)),
    total_max_ms: Number(sortedTotal[sortedTotal.length - 1].toFixed(4)),
    approx_rps: Number((1000 / meanTotal).toFixed(1)),
    rss_before_mb: mb(memBefore.rss),
    rss_after_load_mb: mb(memAfterLoad.rss),
    rss_after_bench_mb: mb(memAfterBench.rss),
    rss_delta_mb: mb(memAfterBench.rss - memBefore.rss),
    heap_used_mb: mb(memAfterBench.heapUsed),
  };
}

async function main(): Promise<void> {
  const spec = loadFeatureSpec(resolve("..", "artifacts", "feature_spec.json"));
  const restLines = readFileSync(resolve("..", "data", "rest_eval", "rest_api_eval.jsonl"), "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const requests: HttpRequestInput[] = restLines.map((l) => JSON.parse(l));

  const baselineMem = process.memoryUsage();
  const results = [];
  for (const name of ["rf", "xgb", "mlp"]) {
    const onnxPath = resolve("..", "artifacts", "models", `${name}.onnx`);
    results.push(await benchModel(name, onnxPath, requests, spec));
  }

  const outDir = resolve("..", "artifacts", "reports");
  mkdirSync(outDir, { recursive: true });
  const outFilename = parseOutFilename(process.argv.slice(2));
  const payload = {
    runtime: detectRuntime(),
    platform: `${process.platform}-${process.arch}`,
    baseline_rss_mb: mb(baselineMem.rss),
    baseline_heap_used_mb: mb(baselineMem.heapUsed),
    final_rss_mb: mb(process.memoryUsage().rss),
    benchmarks: results,
  };
  writeFileSync(resolve(outDir, outFilename), JSON.stringify(payload, null, 2), "utf-8");
  console.log(JSON.stringify(payload, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
