import { expect, test } from "@playwright/test";

import {
  MixQueue,
  dbToGain,
  formatDb,
  gainToDb,
  isAudible,
  mixSummary,
  overlayTracks,
  sliderValue,
  type MixPatch,
  type Track,
} from "../../src/workspace/mixer";

const track = (id: string, over: Partial<Track> = {}): Track => ({
  id,
  name: id,
  muted: false,
  solo: false,
  gain: 1,
  pan: 0,
  ...over,
});

test.describe("gain", () => {
  test("decibel conversion is exact at unity and silent at the bottom", () => {
    expect(dbToGain(0)).toBe(1);
    expect(dbToGain(-60)).toBe(0);
    expect(dbToGain(-80)).toBe(0);
    expect(dbToGain(-6)).toBeCloseTo(0.5012, 4);
    expect(gainToDb(0)).toBe(-Infinity);
    expect(gainToDb(2)).toBeCloseTo(6.0206, 3);
  });

  test("never exceeds the engine's limit of 4, nor goes below 0", () => {
    for (let db = -100; db <= 40; db += 0.5) {
      const gain = dbToGain(db);
      expect(gain).toBeGreaterThanOrEqual(0);
      expect(gain).toBeLessThanOrEqual(4);
    }
    expect(dbToGain(12)).toBeLessThan(4);
  });

  test("the slider position is clamped; the readout keeps the true value", () => {
    expect(sliderValue(0)).toBe(-60);
    expect(sliderValue(4)).toBe(12);
    expect(sliderValue(1)).toBe(0);
    expect(sliderValue(0.35)).toBe(-9);
    expect(formatDb(0.35)).toBe("−9.1 dB");
    expect(formatDb(1)).toBe("0.0 dB");
    expect(formatDb(2)).toBe("+6.0 dB");
    expect(formatDb(0)).toBe("−∞ dB (silent)");
  });
});

test.describe("audibility and summary", () => {
  test("follows the engine rule for every combination", () => {
    for (let bits = 0; bits < 64; bits++) {
      const tracks = [0, 1, 2].map((i) =>
        track(`t${String(i)}`, { muted: !!(bits & (1 << i)), solo: !!(bits & (8 << i)) }),
      );
      const anySolo = tracks.some((t) => t.solo);
      for (const t of tracks) {
        const expected = !t.muted && (anySolo ? t.solo : true);
        expect(isAudible(t, anySolo)).toBe(expected);
      }
    }
  });

  test("says that mute wins over solo and that several solos play together", () => {
    expect(mixSummary([track("a"), track("b")]).text).toBe("All tracks are audible.");
    const both = mixSummary([track("a", { muted: true, solo: true }), track("b")]);
    expect(both.text).toContain("mute wins over solo");
    expect(both.text).toContain("No track is audible.");
    const two = mixSummary([track("a", { solo: true }), track("b", { solo: true }), track("c")]);
    expect(two.soloed).toEqual(["a", "b"]);
    expect(two.silent).toEqual(["c"]);
  });
});

test.describe("overlay", () => {
  test("later layers win and untouched tracks are unchanged", () => {
    const tracks = [track("a"), track("b")];
    const out = overlayTracks(tracks, [
      new Map<string, MixPatch>([["a", { gain: 0.5, muted: true }]]),
      new Map<string, MixPatch>([["a", { muted: false }]]),
    ]);
    expect(out[0]).toMatchObject({ gain: 0.5, muted: false });
    expect(out[1]).toBe(tracks[1]);
  });
});

function deferred<T>() {
  let resolve: (v: T) => void = () => undefined;
  let reject: (e: Error) => void = () => undefined;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test.describe("MixQueue", () => {
  test("sends one request at a time, in order, and merges waiting changes per track", async () => {
    const sent: [string, MixPatch][] = [];
    const gates: ReturnType<typeof deferred<{ revision: number }>>[] = [];
    const queue = new MixQueue(
      (id, patch) => {
        sent.push([id, patch]);
        const gate = deferred<{ revision: number }>();
        gates.push(gate);
        return gate.promise;
      },
      () => undefined,
      () => undefined,
      () => undefined,
    );
    queue.set("a", { gain: 0.1 });
    queue.set("a", { gain: 0.2 });
    queue.set("a", { gain: 0.3 });
    queue.set("b", { muted: true });
    queue.set("a", { solo: true });
    expect(sent).toEqual([["a", { gain: 0.1 }]]); // the rest waits behind the request in flight
    expect(queue.pending().get("a")).toEqual({ gain: 0.3, solo: true });
    expect(queue.pending().get("b")).toEqual({ muted: true });

    gates[0]?.resolve({ revision: 1 });
    await expect.poll(() => sent.length).toBe(2);
    expect(sent[1]).toEqual(["a", { gain: 0.3, solo: true }]); // merged: the last value wins
    gates[1]?.resolve({ revision: 2 });
    await expect.poll(() => sent.length).toBe(3);
    expect(sent[2]).toEqual(["b", { muted: true }]);
    gates[2]?.resolve({ revision: 3 });
    await queue.idle();
    expect(queue.pending().size).toBe(0);
  });

  test("idle waits for everything the user changed", async () => {
    const gate = deferred<{ revision: number }>();
    const queue = new MixQueue(
      () => gate.promise,
      () => undefined,
      () => undefined,
      () => undefined,
    );
    await queue.idle(); // nothing to wait for
    queue.set("a", { muted: true });
    let done = false;
    void queue.idle().then(() => {
      done = true;
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(done).toBe(false);
    gate.resolve({ revision: 5 });
    await expect.poll(() => done).toBe(true);
  });

  test("a failed request reports once, drops that change and keeps going", async () => {
    const errors: string[] = [];
    let calls = 0;
    const queue = new MixQueue(
      (_id, patch) => {
        calls += 1;
        return patch.gain === 9
          ? Promise.reject(new Error("refused"))
          : Promise.resolve({ revision: calls });
      },
      () => undefined,
      () => undefined,
      (m) => errors.push(m),
    );
    queue.set("a", { gain: 9 });
    queue.set("b", { muted: true });
    await queue.idle();
    expect(errors).toEqual(["refused"]);
    expect(calls).toBe(2);
    expect(queue.pending().size).toBe(0);
  });

  test("closing drops what was not sent and releases waiters", async () => {
    const gate = deferred<{ revision: number }>();
    const sent: string[] = [];
    const queue = new MixQueue(
      (id) => {
        sent.push(id);
        return gate.promise;
      },
      () => undefined,
      () => undefined,
      () => undefined,
    );
    queue.set("a", { muted: true });
    queue.set("b", { muted: true });
    const idle = queue.idle();
    queue.close();
    await idle;
    gate.resolve({ revision: 1 });
    await new Promise((r) => setTimeout(r, 20));
    expect(sent).toEqual(["a"]); // "b" belonged to the project that was left and is never sent
    queue.set("c", { muted: true });
    expect(sent).toEqual(["a"]);
  });
});
