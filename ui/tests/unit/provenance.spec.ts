import { expect, test } from "@playwright/test";

import type { Stem } from "../../src/api/client";
import { details, summarize } from "../../src/separation/provenance";

const base = {
  id: "s",
  name: "Center",
  parent_source_id: "p",
  parent_name: "song.wav",
  sha256: "a".repeat(64),
  test_double: false,
  genuine_separation: true,
  publishable: true,
  publishing_blockers: [] as string[],
  license: {
    clearance: "cleared",
    weights_license: "confirmed",
    commercial_use: "confirmed",
    redistribution: "confirmed",
    training_data: "confirmed",
    outputs: "confirmed",
    checked_on: "2026-11-01",
    notes: "",
  },
  provenance: {
    model_id: "m",
    model_version: "2",
    model_identity: "id",
    backend: "cpu",
    segment_samples: 1000,
    overlap: 0.25,
    resum_error_db: -60,
    parent_pcm_sha256: "b".repeat(64),
    created_at: "2026-11-11",
  },
  integrity: { status: "ok", detail: null, content_verified: true },
};
const stem = (over: Record<string, unknown> = {}) => ({ ...base, ...over }) as unknown as Stem;
const clearance = (c: string) => stem({ license: { ...base.license, clearance: c } });

test("a test double is never described as a separation", () => {
  const s = summarize(
    stem({
      test_double: true,
      genuine_separation: false,
      publishable: false,
      publishing_blockers: ["test double"],
    }),
  );
  expect(s.origin).toBe("Test double, not real separation");
  expect(s.publishing).toBe("Local use only");
  expect(details(stem({ test_double: true }))[0]?.value).toContain("not a real separator");
});

test("a model output names its model and the engine's clearance", () => {
  expect(summarize(stem()).origin).toBe("Separated by m 2");
  expect(summarize(stem()).clearanceTone).toBe("ok");
  expect(summarize(clearance("restricted")).clearanceTone).toBe("bad");
  expect(summarize(clearance("unresolved")).clearance).toBe("Model license unresolved");
});

test("details are complete and hashes are shortened", () => {
  const d = Object.fromEntries(
    details(stem({ integrity: { status: "damaged", detail: "size changed" } })).map((f) => [
      f.label,
      f.value,
    ]),
  );
  expect(d.Overlap).toBe("25%");
  expect(d["Re-sum error"]).toBe("-60.0 dB");
  expect(d["Parent audio hash"]).toBe("bbbbbbbbbbbbbbbb…");
  expect(d.Integrity).toBe("damaged: size changed");
  expect(Object.keys(d)).toContain("Weights license");
});
