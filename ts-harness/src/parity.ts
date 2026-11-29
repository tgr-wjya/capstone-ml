import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { extractFeatures, loadFeatureSpec, type HttpRequestInput } from "./features.js";

interface ParityCase {
  request: HttpRequestInput;
  canonical_text: string;
  expected: number[];
}

function main(): void {
  const specPath = process.argv[2] ?? resolve("..", "tests", "fixtures", "parity_spec.json");
  const casesPath = process.argv[3] ?? resolve("..", "tests", "fixtures", "parity_cases.json");
  const spec = loadFeatureSpec(specPath);
  const cases: ParityCase[] = JSON.parse(readFileSync(casesPath, "utf-8"));

  let maxDiff = 0;
  for (let idx = 0; idx < cases.length; idx++) {
    const actual = extractFeatures(cases[idx].request, spec);
    for (let i = 0; i < spec.total_features; i++) {
      const diff = Math.abs(actual[i] - cases[idx].expected[i]);
      if (diff > maxDiff) maxDiff = diff;
    }
  }
  console.log(JSON.stringify({ cases: cases.length, max_abs_diff: maxDiff, pass: maxDiff < 1e-5 }));
  if (maxDiff >= 1e-5) {
    process.exit(1);
  }
}

main();
