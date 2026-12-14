import assert from "node:assert/strict";
import test from "node:test";
import { spark } from "../console/static/charts.js";

test("RMS sparkline stays within the SVG for wide ranges", () => {
  assert.match(spark([1e-10, 1, 1e10]), /0.0,29.0 52.0,16.0 104.0,3.0/);
});

test("Single and constant inputs yield finite coordinates", () => {
  for (const series of [[1], [3, 3]]) {
    assert.doesNotMatch(spark(series), /NaN|Infinity/);
  }
});
