import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { extractFeatures, loadFeatureSpec } from "../src/features.js";

describe("Python <-> TypeScript feature parity", () => {
  it("matches Python float32[1008] vectors within 1e-5 across 50 edge cases", () => {
    const spec = loadFeatureSpec(resolve("..", "tests", "fixtures", "parity_spec.json"));
    const cases = JSON.parse(
      readFileSync(resolve("..", "tests", "fixtures", "parity_cases.json"), "utf-8")
    );
    expect(cases.length).toBe(50);

    for (const c of cases) {
      const actual = extractFeatures(c.request, spec);
      expect(actual.length).toBe(1008);
      for (let i = 0; i < 1008; i++) {
        expect(Math.abs(actual[i] - c.expected[i])).toBeLessThan(1e-5);
      }
    }
  });
});
