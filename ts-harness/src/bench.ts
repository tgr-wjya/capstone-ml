import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import * as ort from "onnxruntime-node";
import { extractFeatures, loadFeatureSpec, type HttpRequestInput } from "./features.js";

function percentile(sorted: number[], p: number): number {
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return sorted[idx];
}

async function benchModel(
  modelName: string,
  onnxPath: string,
  requests: HttpRequestInput[],
  spec: ReturnType<typeof loadFeatureSpec>,
  warmup = 100,
  iters = 1000
) {
  const session = await ort.InferenceSession.create(onnxPath, {
    executionProviders: ["cpu"],
  });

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
    total_p50_ms: Number(percentile(sortedTotal, 50).toFixed(4)),
    total_p95_ms: Number(percentile(sortedTotal, 95).toFixed(4)),
    total_p99_ms: Number(percentile(sortedTotal, 99).toFixed(4)),
    approx_rps: Number((1000 / meanTotal).toFixed(1)),
  };
}

async function main(): Promise<void> {
  const spec = loadFeatureSpec(resolve("..", "artifacts", "feature_spec.json"));
  const restLines = readFileSync(resolve("..", "data", "rest_eval", "rest_api_eval.jsonl"), "utf-8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const requests: HttpRequestInput[] = restLines.map((l) => JSON.parse(l));

  const results = [];
  for (const name of ["rf", "xgb", "mlp"]) {
    const onnxPath = resolve("..", "artifacts", "models", `${name}.onnx`);
    results.push(await benchModel(name, onnxPath, requests, spec));
  }

  const outDir = resolve("..", "artifacts", "reports");
  mkdirSync(outDir, { recursive: true });
  const payload = {
    runtime: `node ${process.version}`,
    platform: `${process.platform}-${process.arch}`,
    benchmarks: results,
  };
  writeFileSync(resolve(outDir, "latency_report.json"), JSON.stringify(payload, null, 2), "utf-8");
  console.log(JSON.stringify(payload, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
