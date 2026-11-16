import { expect, test } from "@playwright/test";

import type { ProjectView, Stem } from "../../src/api/client";
import {
  audibleClips,
  describe,
  healthMap,
  sourceHealth,
  assessPlayback,
  playbackImpact,
} from "../../src/workspace/health";
import { LimitedQueue, isAbort } from "../../src/workspace/peaksQueue";

type Source = ProjectView["sources"][number];
type Track = ProjectView["tracks"][number];
type Clip = ProjectView["clips"][number];

const source = (id: string, status: Source["status"], derived: boolean): Source =>
  ({
    id,
    original_name: `${id}.wav`,
    status,
    derived: derived ? { kind: "separation", parent_source_id: "p" } : null,
    media: { path: derived ? `sources/${id}.wav` : `cache/media/${id}.wav` },
  }) as Source;

const track = (id: string, over: Partial<Track> = {}): Track => ({
  id,
  name: id,
  muted: false,
  solo: false,
  gain: 1,
  pan: 0,
  ...over,
});
const clip = (id: string, trackId: string, sourceId: string): Clip => ({
  id,
  track_id: trackId,
  source_id: sourceId,
  source_in: 0,
  timeline_start: 0,
  duration: 10,
  time_map: [],
  gain: 1,
  fade_in: 0,
  fade_out: 0,
});
const stemInfo = (id: string, status: Stem["integrity"]["status"], detail: string | null): Stem =>
  ({ id, integrity: { status, detail, content_verified: false } }) as Stem;

test.describe("source health", () => {
  test("follows the engine's status; a stem's missing file is a problem, an original's is not", () => {
    expect(sourceHealth(source("a", "ok", true)).state).toBe("ok");
    expect(sourceHealth(source("a", "damaged", true)).state).toBe("damaged");
    expect(sourceHealth(source("a", "needs_rebuild", false)).state).toBe("needs_rebuild");
    expect(sourceHealth(source("a", "missing_original", true)).state).toBe("missing");
    // The decoded media still mixes without the imported original; only a rebuild needs it.
    expect(sourceHealth(source("a", "missing_original", false)).state).toBe("ok");
    expect(sourceHealth(undefined).state).toBe("ok");
  });

  test("uses the engine's wording only when it describes the same state", () => {
    const s = source("a", "damaged", true);
    expect(sourceHealth(s, stemInfo("a", "damaged", "damaged (its size changed)"))).toEqual({
      state: "damaged",
      detail: "damaged (its size changed)",
    });
    // A stale listing that still says "ok" or another state adds nothing.
    expect(sourceHealth(s, stemInfo("a", "ok", null))).toEqual({ state: "damaged" });
    expect(sourceHealth(s, stemInfo("a", "missing", "missing"))).toEqual({ state: "damaged" });
  });

  test("describe prefers the engine's text, then the plain label", () => {
    expect(describe({ state: "damaged", detail: "damaged (its size changed)" })).toBe(
      "Damaged (its size changed)",
    );
    expect(describe({ state: "needs_rebuild" })).toBe("Rebuild needed");
    expect(describe({ state: "missing" })).toBe("Missing");
    expect(describe({ state: "ok" })).toBe("");
  });
});

test.describe("what stops playback", () => {
  const project = () => ({
    sources: [
      source("orig", "ok", false),
      source("s1", "damaged", true),
      source("s2", "ok", true),
      source("unused", "missing_original", true),
    ],
    tracks: [track("t0"), track("t1"), track("t2")],
    clips: [clip("c0", "t0", "orig"), clip("c1", "t1", "s1"), clip("c2", "t2", "s2")],
  });

  test("an audible clip of an unusable source does", () => {
    const p = project();
    const found = assessPlayback(p, healthMap(p, [])).blocking;
    expect(found.map((u) => u.sourceId)).toEqual(["s1"]);
    expect(found[0]?.name).toBe("s1.wav");
  });

  test("an unusable source that no clip uses does not", () => {
    const p = project(); // "unused" is missing but has no clip
    p.clips = p.clips.filter((c) => c.source_id !== "s1");
    expect(assessPlayback(p, healthMap(p, [])).blocking).toEqual([]);
  });

  test("a muted track, or a track left out by solo, is not mixed and does not", () => {
    const muted = project();
    muted.tracks = [track("t0"), track("t1", { muted: true }), track("t2")];
    expect(assessPlayback(muted, healthMap(muted, [])).blocking).toEqual([]);

    const solo = project();
    solo.tracks = [track("t0"), track("t1"), track("t2", { solo: true })];
    expect(audibleClips(solo).map((c) => c.id)).toEqual(["c2"]);
    expect(assessPlayback(solo, healthMap(solo, [])).blocking).toEqual([]);

    const soloBad = project();
    soloBad.tracks = [track("t0"), track("t1", { solo: true }), track("t2")];
    expect(assessPlayback(soloBad, healthMap(soloBad, [])).blocking.map((u) => u.sourceId)).toEqual(
      ["s1"],
    );
  });

  test("a source used by several clips is listed once", () => {
    const p = project();
    p.clips.push(clip("c3", "t0", "s1"));
    expect(assessPlayback(p, healthMap(p, [])).blocking).toHaveLength(1);
  });

  test("a healthy project has nothing to report", () => {
    const p = project();
    p.sources = p.sources.map((s) => ({ ...s, status: "ok" }));
    expect(assessPlayback(p, healthMap(p, [])).blocking).toEqual([]);
  });
});

const aborted = (promise: Promise<unknown>) =>
  promise.then(
    () => false,
    (error: unknown) => isAbort(error),
  );

test.describe("request queue", () => {
  const deferred = () => {
    let resolve: (v: number) => void = () => undefined;
    const promise = new Promise<number>((r) => {
      resolve = r;
    });
    return { promise, resolve };
  };

  test("never runs more than the limit at once and keeps order", async () => {
    const queue = new LimitedQueue(2);
    const gates = [deferred(), deferred(), deferred(), deferred()];
    const started: number[] = [];
    const controller = new AbortController();
    const results = gates.map((g, i) =>
      queue.run(() => {
        started.push(i);
        return g.promise;
      }, controller.signal),
    );
    expect(started).toEqual([0, 1]);
    expect(queue.active).toBe(2);
    expect(queue.queued).toBe(2);
    gates[0]?.resolve(10);
    await results[0];
    await new Promise((done) => setTimeout(done, 0)); // let the queue take its next task
    expect(started).toEqual([0, 1, 2]);
    expect(queue.active).toBe(2);
    gates[1]?.resolve(11);
    gates[2]?.resolve(12);
    gates[3]?.resolve(13);
    expect(await Promise.all(results)).toEqual([10, 11, 12, 13]);
    expect(queue.active).toBe(0);
    expect(queue.queued).toBe(0);
  });

  test("a waiting task that is aborted never starts and frees its place", async () => {
    const queue = new LimitedQueue(1);
    const first = deferred();
    const live = new AbortController();
    const running = queue.run(() => first.promise, live.signal);
    const cancel = new AbortController();
    let ran = false;
    const waiting = queue.run(() => {
      ran = true;
      return Promise.resolve(1);
    }, cancel.signal);
    expect(queue.queued).toBe(1);
    cancel.abort();
    expect(await aborted(waiting)).toBe(true);
    expect(queue.queued).toBe(0);
    first.resolve(5);
    expect(await running).toBe(5);
    expect(ran).toBe(false);
  });

  test("aborting a running task frees its place for the next one", async () => {
    const queue = new LimitedQueue(1);
    const controller = new AbortController();
    // A task that, like a cancelled fetch, rejects when its signal is aborted.
    const running = queue.run(
      (signal) =>
        new Promise<number>((_resolve, reject) => {
          signal.addEventListener("abort", () => {
            reject(new DOMException("Request cancelled", "AbortError"));
          });
        }),
      controller.signal,
    );
    const other = new AbortController();
    const next = queue.run(() => Promise.resolve(9), other.signal);
    expect(queue.active).toBe(1);
    expect(queue.queued).toBe(1);
    controller.abort();
    expect(await aborted(running)).toBe(true);
    expect(await next).toBe(9);
    await new Promise((done) => setTimeout(done, 0)); // let the queue settle after the last task
    expect(queue.active).toBe(0);
    expect(queue.queued).toBe(0);
  });

  test("an already aborted signal is rejected without running", async () => {
    const queue = new LimitedQueue(1);
    const controller = new AbortController();
    controller.abort();
    let ran = false;
    expect(
      await aborted(
        queue.run(() => {
          ran = true;
          return Promise.resolve(1);
        }, controller.signal),
      ),
    ).toBe(true);
    expect(ran).toBe(false);
  });

  test("a failing task still lets the next one start", async () => {
    const queue = new LimitedQueue(1);
    const live = new AbortController();
    const bad = queue.run(() => Promise.reject(new Error("boom")), live.signal);
    const good = queue.run(() => Promise.resolve(7), live.signal);
    await expect(bad).rejects.toThrow("boom");
    expect(await good).toBe(7);
  });
});

test.describe("waveform data is not audio", () => {
  test("a stem that only needs its peaks rebuilt still plays", () => {
    const stem = source("s", "needs_rebuild", true);
    expect(playbackImpact(stem, { state: "needs_rebuild" })).toBe("allows");
  });

  test("a missing or damaged stem never does", () => {
    expect(playbackImpact(source("s", "damaged", true), { state: "damaged" })).toBe("blocks");
    expect(playbackImpact(source("s", "missing_original", true), { state: "missing" })).toBe(
      "blocks",
    );
  });

  test("an original that needs a rebuild cannot be judged from the view: the engine is asked", () => {
    expect(playbackImpact(source("o", "needs_rebuild", false), { state: "needs_rebuild" })).toBe(
      "unknown",
    );
    const noMedia = { ...source("s", "needs_rebuild", true), media: null } as Source;
    expect(playbackImpact(noMedia, { state: "needs_rebuild" })).toBe("unknown");
  });

  test("an assessment sorts blocking, uncertain and rebuild-only audio", () => {
    const p = {
      sources: [
        source("bad", "damaged", true),
        source("peaks", "needs_rebuild", true),
        source("orig", "needs_rebuild", false),
        source("fine", "ok", true),
      ],
      tracks: [track("t")],
      clips: [
        clip("c1", "t", "bad"),
        clip("c2", "t", "peaks"),
        clip("c3", "t", "orig"),
        clip("c4", "t", "fine"),
      ],
    };
    const a = assessPlayback(p, healthMap(p, []));
    expect(a.blocking.map((u) => u.sourceId)).toEqual(["bad"]);
    expect(a.uncertain.map((u) => u.sourceId)).toEqual(["orig"]);
    expect(a.rebuildOnly.map((u) => u.sourceId)).toEqual(["peaks"]);
  });

  test("with only peaks missing nothing blocks and nothing is uncertain", () => {
    const p = {
      sources: [source("peaks", "needs_rebuild", true)],
      tracks: [track("t")],
      clips: [clip("c", "t", "peaks")],
    };
    const a = assessPlayback(p, healthMap(p, []));
    expect(a.blocking).toEqual([]);
    expect(a.uncertain).toEqual([]);
  });
});
