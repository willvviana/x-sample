import { expect, test } from "@playwright/test";

import type { ExportVerdict } from "../../src/api/client";
import { clippingNote, targetKey, verdictLines } from "../../src/workspace/exportVerdict";
import { previewWindow } from "../../src/workspace/previewWindow";

const verdict = (over: Partial<ExportVerdict["publishing"]>, empty = false): ExportVerdict => ({
  kind: "selection",
  empty,
  local: { allowed: true, note: "" },
  publishing: { blocked: false, reasons: [], unchecked: ["not checked"], ...over },
  sources: [],
});

test("saving is always allowed and publishing is never declared cleared", () => {
  const open = verdictLines(verdict({}));
  expect(open.local).toBe("Save to this computer: allowed");
  expect(open.publishing).toBe("Publish commercially: no model-license blocker found");
  expect(open.notes).toEqual(["not checked"]);
  expect(`${open.publishing} ${open.notes.join(" ")}`).not.toMatch(/cleared|allowed/);

  const blocked = verdictLines(verdict({ blocked: true, reasons: ["a: test double"] }));
  expect(blocked.local).toBe("Save to this computer: allowed");
  expect(blocked.publishing).toBe("Publish commercially: blocked");
  expect(blocked.tone).toBe("bad");
  expect(blocked.reasons).toEqual(["a: test double"]);

  expect(verdictLines(verdict({}, true)).publishing).toContain("nothing audible");
  expect(targetKey({ kind: "sample", sampleId: "s" })).not.toBe(
    targetKey({ kind: "selection", start: 0, end: 1 }),
  );
});

test("clipping is reported only when it happened, and differently for float files", () => {
  expect(clippingNote("PCM_16", { clipped_samples: 0, peak: 0.5 })).toBeUndefined();
  expect(clippingNote("PCM_16", undefined)).toBeUndefined();
  expect(clippingNote("PCM_16", { clipped_samples: 12, peak: 1.5 })).toBe(
    "12 samples were clipped (peak 1.50, full scale is 1.00). Lower a track's gain and export again.",
  );
  expect(clippingNote("FLOAT", { clipped_samples: 12, peak: 1.5 })).toContain(
    "A float file keeps them",
  );
});

test("a preview window says what plays and where to continue", () => {
  expect(previewWindow(0, 100, 100, 10, 120, false)).toEqual({
    note: undefined,
    continueAt: undefined,
  });
  const cut = previewWindow(0, 1200, 1300, 10, 120, false);
  expect(cut.continueAt).toBe(1200);
  expect(cut.note).toContain("playing 0.00 s to 120.00 s of 130.00 s");
  const selected = previewWindow(0, 1200, 1300, 10, 120, true);
  expect(selected.continueAt).toBeUndefined();
  expect(selected.note).toContain("Select a shorter range");
});
