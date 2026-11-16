import { expect, test } from "@playwright/test";

import type { ProjectView, Stem } from "../../src/api/client";
import {
  deriveGroups,
  displayRows,
  runIdentity,
  licenseNote,
  loadCollapsed,
  placementSample,
  saveCollapsed,
  stemRuns,
} from "../../src/separation/groups";

type Source = ProjectView["sources"][number];
type Track = ProjectView["tracks"][number];
type Clip = ProjectView["clips"][number];

const gid = (parent: string, run: string, model: string) => `${parent}/${model}|1|${run}|1000|0.25`;

function original(id: string, name: string): Source {
  return { id, original_name: name, origin: "import", status: "ok", derived: null } as Source;
}

function stem(id: string, parent: string, run: string, name: string, model = "m"): Source {
  return {
    id,
    original_name: `${parent} - ${name}`,
    origin: "separation",
    status: "ok",
    derived: {
      kind: "separation",
      parent_source_id: parent,
      provenance_key: `${run}-${name}`, // per stem in the engine: never names a run
      stem: name,
      model_id: model,
      model_version: "1",
      model_identity: run,
      segment_samples: 1000,
      overlap: 0.25,
    },
  } as Source;
}

const track = (id: string): Track => ({ id, name: id, muted: false, solo: false, gain: 1, pan: 0 });
const clip = (id: string, trackId: string, sourceId: string): Clip => ({
  id,
  track_id: trackId,
  source_id: sourceId,
  source_in: 0,
  timeline_start: 0,
  duration: 100,
  time_map: [],
  gain: 1,
  fade_in: 0,
  fade_out: 0,
});

// One original on its own track, two stems of run A on two tracks, one stem of run B (another
// model) and an ordinary track in between.
function project() {
  return {
    sources: [
      original("src_a", "song.wav"),
      stem("st_a1", "src_a", "runA", "one", "model-x"),
      stem("st_a2", "src_a", "runA", "two", "model-x"),
      stem("st_b1", "src_a", "runB", "one", "model-y"),
      original("src_other", "other.wav"),
    ],
    tracks: [track("t_orig"), track("t_a1"), track("t_plain"), track("t_a2"), track("t_b1")],
    clips: [
      clip("c0", "t_orig", "src_a"),
      clip("c1", "t_a1", "st_a1"),
      clip("c2", "t_plain", "src_other"),
      clip("c3", "t_a2", "st_a2"),
      clip("c4", "t_b1", "st_b1"),
    ],
  };
}

test.describe("group identity", () => {
  test("a group is one run of one parent; two runs never merge", () => {
    const groups = deriveGroups(project());
    expect(groups.map((g) => g.id)).toEqual([
      gid("src_a", "runA", "model-x"),
      gid("src_a", "runB", "model-y"),
    ]);
    expect(groups[0]?.trackIds).toEqual(["t_a1", "t_a2"]);
    expect(groups[1]?.trackIds).toEqual(["t_b1"]);
    expect(groups[0]?.clipIds).toEqual(["c1", "c3"]);
  });

  test("labels name the parent and the model, never an instrument", () => {
    const [a, b] = deriveGroups(project());
    expect(a?.label).toBe("song.wav · model-x");
    expect(b?.label).toBe("song.wav · model-y");
    for (const g of deriveGroups(project())) expect(g.label).not.toMatch(/vocal|drum|bass/i);
  });

  test("two runs of the same model on one parent are numbered", () => {
    const p = project();
    p.sources.push(stem("st_c1", "src_a", "runC", "one", "model-x"));
    p.tracks.push(track("t_c1"));
    p.clips.push(clip("c5", "t_c1", "st_c1"));
    expect(deriveGroups(p).map((g) => g.label)).toEqual([
      "song.wav · model-x",
      "song.wav · model-y",
      "song.wav · model-x (2)",
    ]);
  });

  test("the original and ordinary tracks are never in a group", () => {
    const ids = deriveGroups(project()).flatMap((g) => g.trackIds);
    expect(ids).not.toContain("t_orig");
    expect(ids).not.toContain("t_plain");
  });

  test("a track mixing runs, or stems with ordinary audio, stays an ordinary track", () => {
    const p = project();
    p.clips.push(clip("mix1", "t_a1", "st_b1")); // t_a1 now holds run A and run B
    p.clips.push(clip("mix2", "t_a2", "src_other")); // t_a2 now holds a stem and ordinary audio
    const groups = deriveGroups(p);
    expect(groups.flatMap((g) => g.trackIds)).toEqual(["t_b1"]);
  });

  test("empty tracks and tracks of a removed parent are handled", () => {
    const p = project();
    p.tracks.push(track("t_empty"));
    p.sources = p.sources.filter((s) => s.id !== "src_a");
    const groups = deriveGroups(p);
    expect(groups.map((g) => g.parentName)).toEqual(["removed source", "removed source"]);
    expect(groups.flatMap((g) => g.trackIds)).not.toContain("t_empty");
  });
});

test.describe("lane order", () => {
  test("a group's tracks sit together at the place of its first track", () => {
    const p = project();
    const rows = displayRows(p.tracks, deriveGroups(p));
    expect(
      rows.map((r) =>
        r.kind === "track"
          ? r.track.id
          : `group:${r.group.id}:${r.tracks.map((t) => t.id).join("+")}`,
      ),
    ).toEqual([
      "t_orig",
      `group:${gid("src_a", "runA", "model-x")}:t_a1+t_a2`,
      "t_plain",
      `group:${gid("src_a", "runB", "model-y")}:t_b1`,
    ]);
  });
  test("without groups the order is the project's", () => {
    const p = project();
    expect(displayRows(p.tracks, []).map((r) => (r.kind === "track" ? r.track.id : "?"))).toEqual(
      p.tracks.map((t) => t.id),
    );
  });
});

test.describe("runs of a source", () => {
  test("each run lists its stems and those not yet on the timeline", () => {
    const p = project();
    p.clips = p.clips.filter((c) => c.id !== "c3"); // st_a2 is off the timeline
    const runs = stemRuns(p, "src_a");
    expect(runs.map((r) => r.key)).toEqual([
      "model-x|1|runA|1000|0.25",
      "model-y|1|runB|1000|0.25",
    ]);
    expect(runs[0]?.stems.map((s) => s.id)).toEqual(["st_a1", "st_a2"]);
    expect(runs[0]?.unplaced.map((s) => s.id)).toEqual(["st_a2"]);
    expect(runs[1]?.unplaced).toEqual([]);
  });
  test("another source's stems are not offered", () => {
    const p = project();
    p.sources.push(stem("st_o1", "src_other", "runZ", "one"));
    expect(stemRuns(p, "src_a")).toHaveLength(2);
    expect(stemRuns(p, undefined)).toEqual([]);
  });
});

test.describe("placement position", () => {
  test("the playhead by default, or sample 0; always a whole non-negative sample", () => {
    expect(placementSample("playhead", 132300)).toBe(132300);
    expect(placementSample("playhead", 10.6)).toBe(11);
    expect(placementSample("playhead", -5)).toBe(0);
    expect(placementSample("start", 132300)).toBe(0);
  });
});

test.describe("licence note", () => {
  const stemInfo = (id: string, over: Partial<Stem>): Stem =>
    ({ id, test_double: false, publishable: true, publishing_blockers: [], ...over }) as Stem;
  test("summarises what the engine says about the group's stems", () => {
    const p = project();
    const [a] = deriveGroups(p);
    if (!a) throw new Error("no group");
    const note = licenseNote(a, p, [
      stemInfo("st_a1", { test_double: true, publishable: false, publishing_blockers: ["why"] }),
      stemInfo("st_a2", {
        test_double: true,
        publishable: false,
        publishing_blockers: ["why", "more"],
      }),
      stemInfo("st_b1", { publishable: true }),
    ]);
    expect(note).toEqual({ testDouble: true, localOnly: true, reasons: ["why", "more"] });
    expect(licenseNote(a, p, [])).toEqual({ testDouble: false, localOnly: false, reasons: [] });
  });
});

class MemoryStorage implements Pick<Storage, "getItem" | "setItem"> {
  data = new Map<string, string>();
  getItem(key: string) {
    return this.data.get(key) ?? null;
  }
  setItem(key: string, value: string) {
    this.data.set(key, value);
  }
}

test.describe("collapse preference", () => {
  test("is stored per project and survives a round trip", () => {
    const storage = new MemoryStorage() as unknown as Storage;
    saveCollapsed("p1", new Set(["g1", "g2"]), storage);
    saveCollapsed("p2", new Set(["g9"]), storage);
    expect([...loadCollapsed("p1", storage)]).toEqual(["g1", "g2"]);
    expect([...loadCollapsed("p2", storage)]).toEqual(["g9"]);
    expect(loadCollapsed("p3", storage).size).toBe(0);
    expect(loadCollapsed(undefined, storage).size).toBe(0);
  });
  test("damaged or unavailable storage means expanded, never an error", () => {
    const bad = new MemoryStorage();
    bad.data.set("xsample.stemgroups.v1.p1", "{not json");
    expect(loadCollapsed("p1", bad as unknown as Storage).size).toBe(0);
    bad.data.set("xsample.stemgroups.v1.p1", JSON.stringify([1, "ok", null]));
    expect([...loadCollapsed("p1", bad as unknown as Storage)]).toEqual(["ok"]);
    const throwing = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    } as unknown as Storage;
    expect(loadCollapsed("p1", throwing).size).toBe(0);
    expect(() => {
      saveCollapsed("p1", new Set(["x"]), throwing);
    }).not.toThrow();
  });
});

test.describe("run identity", () => {
  const base = () => {
    const d = stem("st", "src_a", "runA", "one", "model-x").derived;
    if (!d) throw new Error("no derivation");
    return d;
  };
  test("depends on the model and its settings, not on the stem or on bookkeeping", () => {
    const a = base();
    const same = {
      ...a,
      stem: "two",
      provenance_key: "other-stem-key",
      pcm_sha256: "x",
      backend: "directml",
      created_at: "2030-01-01T00:00:00Z",
      test_double: !a.test_double,
    };
    expect(runIdentity(same)).toBe(runIdentity(a));
    expect(runIdentity({ ...a, model_version: "2" })).not.toBe(runIdentity(a));
    expect(runIdentity({ ...a, model_id: "other" })).not.toBe(runIdentity(a));
    expect(runIdentity({ ...a, model_identity: "other" })).not.toBe(runIdentity(a));
    expect(runIdentity({ ...a, segment_samples: a.segment_samples + 1 })).not.toBe(runIdentity(a));
    expect(runIdentity({ ...a, overlap: 0.5 })).not.toBe(runIdentity(a));
  });
  test("is the same after the manifest is saved and read back", () => {
    const a = base();
    expect(runIdentity(JSON.parse(JSON.stringify(a)) as typeof a)).toBe(runIdentity(a));
    const p = project();
    const again = JSON.parse(JSON.stringify(p)) as ReturnType<typeof project>;
    expect(deriveGroups(again).map((g) => g.id)).toEqual(deriveGroups(p).map((g) => g.id));
  });
});
