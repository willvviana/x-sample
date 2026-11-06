import { expect, test } from "@playwright/test";

import type { SeparationJob } from "../../src/api/client";
import {
  advance,
  canCancel,
  isCancelling,
  isTerminal,
  nextPollDelay,
  phaseText,
  phaseTone,
  progressPercent,
  redactPaths,
  type SeparationPhase,
} from "../../src/separation/phase";

function job(over: Partial<SeparationJob> = {}): SeparationJob {
  return {
    id: "0123456789ab",
    state: "running",
    progress: 0.25,
    message: "Separating (3/12)",
    error: null,
    source_id: "src_0123456789ab",
    model_id: "test-mid-side",
    purpose: "local_edit",
    backend: "cpu",
    stems: [],
    phase: "processing",
    promotion: { status: "not_applicable", added: [], existing: [], repaired: [], adopted: [] },
    complete: false,
    created_at: 1,
    started_at: 2,
    finished_at: null,
    ...over,
  };
}

const PHASES: SeparationPhase[] = [
  "processing",
  "promotion_pending",
  "promoted",
  "discarded",
  "failed",
  "cancelled",
  "promotion_failed",
];
const TERMINAL: SeparationPhase[] = [
  "promoted",
  "discarded",
  "failed",
  "cancelled",
  "promotion_failed",
];

function at(phase: SeparationPhase, over: Partial<SeparationJob> = {}): SeparationJob {
  const state =
    phase === "processing"
      ? "running"
      : phase === "failed"
        ? "failed"
        : phase === "cancelled"
          ? "cancelled"
          : "succeeded";
  return job({ phase, state, complete: TERMINAL.includes(phase), progress: 1, ...over });
}

test.describe("terminal state", () => {
  for (const phase of PHASES) {
    test(`${phase}: terminal only when the engine says complete`, () => {
      const expected = TERMINAL.includes(phase);
      expect(isTerminal(at(phase))).toBe(expected);
      // A terminal phase without `complete` is never treated as the end.
      expect(isTerminal(at(phase, { complete: false }))).toBe(false);
    });
  }

  test("a succeeded job with promotion pending is not finished", () => {
    const pending = at("promotion_pending", { state: "succeeded", complete: false });
    expect(isTerminal(pending)).toBe(false);
    expect(nextPollDelay(pending, 0)).not.toBeNull();
    expect(phaseText(pending)).not.toMatch(/added to the project/i);
  });
});

test.describe("cancellation", () => {
  test("is offered only while the worker can still be stopped", () => {
    expect(canCancel(job({ state: "queued" }))).toBe(true);
    expect(canCancel(job({ state: "running" }))).toBe(true);
    expect(canCancel(job({ state: "cancelling" }))).toBe(false);
    expect(isCancelling(job({ state: "cancelling" }))).toBe(true);
    for (const phase of PHASES.filter((p) => p !== "processing")) {
      expect(canCancel(at(phase))).toBe(false);
    }
  });
});

test.describe("advance", () => {
  test("a different job replaces the previous one", () => {
    const next = job({ id: "ffffffffffff", progress: 0 });
    expect(advance(job(), next)).toBe(next);
    expect(advance(undefined, next)).toBe(next);
  });

  test("the phase never goes backwards", () => {
    const pending = at("promotion_pending", { state: "succeeded" });
    expect(advance(pending, job()).phase).toBe("promotion_pending");
    const promoted = at("promoted", { state: "succeeded" });
    expect(advance(promoted, pending).phase).toBe("promoted");
    expect(advance(promoted, job()).phase).toBe("promoted");
  });

  test("a terminal outcome is final", () => {
    for (const phase of TERMINAL) {
      const done = at(phase);
      for (const other of PHASES) {
        expect(advance(done, at(other, { complete: TERMINAL.includes(other) })).phase).toBe(phase);
      }
    }
  });

  test("forward moves are taken", () => {
    expect(advance(job(), at("promotion_pending", { state: "succeeded" })).phase).toBe(
      "promotion_pending",
    );
    expect(advance(at("promotion_pending", { state: "succeeded" }), at("promoted")).phase).toBe(
      "promoted",
    );
    expect(advance(job(), at("failed")).phase).toBe("failed");
    expect(advance(job(), at("cancelled")).phase).toBe("cancelled");
  });

  test("progress never decreases within a phase", () => {
    const merged = advance(job({ progress: 0.6 }), job({ progress: 0.4, message: "newer" }));
    expect(merged.progress).toBe(0.6);
    expect(merged.message).toBe("newer");
    expect(advance(job({ progress: 0.2 }), job({ progress: 0.7 })).progress).toBe(0.7);
  });
});

test.describe("polling delay", () => {
  test("stops at a terminal outcome", () => {
    for (const phase of TERMINAL) expect(nextPollDelay(at(phase), 0)).toBeNull();
  });
  test("is quick while promotion is pending and steady while processing", () => {
    expect(nextPollDelay(job(), 0)).toBe(500);
    expect(nextPollDelay(at("promotion_pending", { state: "succeeded" }), 0)).toBe(250);
    expect(nextPollDelay(undefined, 0)).toBe(500);
  });
  test("backs off after failures and is capped", () => {
    expect([1, 2, 3, 4, 5, 9].map((n) => nextPollDelay(job(), n))).toEqual([
      1000, 2000, 4000, 5000, 5000, 5000,
    ]);
  });
});

test.describe("text and tone", () => {
  test("every phase has a message and a tone", () => {
    for (const phase of PHASES) {
      expect(phaseText(at(phase)).length).toBeGreaterThan(0);
      expect(["info", "ok", "warn", "bad"]).toContain(phaseTone(at(phase)));
    }
    expect(phaseTone(at("promoted"))).toBe("ok");
    expect(phaseTone(at("failed"))).toBe("bad");
    expect(phaseTone(at("promotion_failed"))).toBe("bad");
    expect(phaseTone(at("cancelled"))).toBe("warn");
    expect(phaseTone(at("discarded"))).toBe("warn");
  });

  test("processing shows the engine's message and percent", () => {
    expect(phaseText(job())).toBe("Separating (3/12) · 25%");
    expect(phaseText(job({ state: "queued" }))).toBe("Waiting to start…");
    expect(phaseText(job({ state: "cancelling" }))).toBe("Cancelling…");
    expect(progressPercent(job({ progress: 7 }))).toBe(100);
    expect(progressPercent(job({ progress: -1 }))).toBe(0);
  });

  test("outcomes repeat the engine's reasons", () => {
    expect(phaseText(at("failed", { error: "Not enough disk space for the stems" }))).toBe(
      "Not enough disk space for the stems",
    );
    expect(
      phaseText(
        at("discarded", {
          promotion: {
            status: "discarded",
            added: [],
            existing: [],
            repaired: [],
            adopted: [],
            error: "The project was closed before the stems were added; they were discarded",
          },
        }),
      ),
    ).toContain("were discarded");
    expect(
      phaseText(
        at("promotion_failed", {
          promotion: {
            status: "failed",
            added: [],
            existing: [],
            repaired: [],
            adopted: [],
            error: "The audio changed while it was being separated",
          },
        }),
      ),
    ).toBe("The audio changed while it was being separated");
    expect(phaseText(at("cancelled"))).toBe("Cancelled. The project is unchanged.");
  });

  test("promoted counts new and existing stems", () => {
    const promo = (added: number, existing: number) =>
      at("promoted", {
        promotion: {
          status: "done",
          added: Array.from({ length: added }, (_, i) => `src_${String(i)}`),
          existing: Array.from({ length: existing }, (_, i) => `src_e${String(i)}`),
          repaired: [],
          adopted: [],
        },
      });
    expect(phaseText(promo(2, 0))).toBe("Stems added to the project (2 added).");
    expect(phaseText(promo(0, 2))).toBe("Stems added to the project (0 added, 2 already there).");
  });

  test("the text never claims real instrument separation", () => {
    for (const phase of PHASES) {
      expect(phaseText(at(phase))).not.toMatch(/vocals|drums|bass|instruments/i);
    }
  });
});

test.describe("redactPaths", () => {
  test("removes Windows, UNC and POSIX paths", () => {
    expect(redactPaths(String.raw`failed on C:\Work\me\Docs\proj\sources\a.wav today`)).toBe(
      "failed on [path] today",
    );
    expect(redactPaths("C:/Work/me/x.wav is bad")).toBe("[path] is bad");
    expect(redactPaths(String.raw`\\server\share\file.wav`)).toBe("[path]");
    expect(redactPaths("cannot read /home/me/project/cache/media/a.wav now")).toBe(
      "cannot read [path] now",
    );
    expect(redactPaths('open "/var/data/x.wav"')).toBe('open "[path]"');
  });
  test("leaves ordinary text alone", () => {
    for (const text of [
      "Not enough disk space for the separated stems",
      "The audio is 48000 Hz and test-mid-side needs 44100 Hz",
      "3/4 done",
      "left/right channels",
    ]) {
      expect(redactPaths(text)).toBe(text);
    }
  });
  test("phase texts built from engine errors are redacted", () => {
    expect(phaseText(at("failed", { error: String.raw`could not read C:\p\a.wav` }))).toBe(
      "could not read [path]",
    );
  });
});
