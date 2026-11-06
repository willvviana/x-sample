import type { ProjectView, Stem } from "../api/client";

/**
 * Stem groups are a view over tracks, clips and sources the project already has. Nothing here is
 * stored: a group is identified by the run that made its stems (parent source plus the model and
 * settings, see `runIdentity`), so two runs of the same parent never merge, and a track that mixes stems of
 * different runs, or stems with ordinary audio, is shown as an ordinary track.
 * Pure functions, no React and no I/O (except the explicit storage helpers at the end).
 */

type Source = ProjectView["sources"][number];
type Track = ProjectView["tracks"][number];
type Clip = ProjectView["clips"][number];
type Shape = Pick<ProjectView, "tracks" | "clips" | "sources">;

export interface StemGroup {
  /** `parent source id / run identity` (model and settings): one separation run of one source. */
  id: string;
  parentId: string;
  parentName: string;
  modelId: string;
  label: string;
  trackIds: string[];
  clipIds: string[];
}

type Derived = NonNullable<Source["derived"]>;

/**
 * What makes two stems come from the same run: the model (id, version, identity) and the
 * settings. The engine's `provenance_key` is per stem (it includes the stem name), so it cannot
 * name a run. The same model and settings on the same audio give the same stems, so that is one
 * run; another model or other settings is another run.
 */
export function runIdentity(d: Derived): string {
  return [d.model_id, d.model_version, d.model_identity, d.segment_samples, d.overlap].join("|");
}

function runKey(source: Source | undefined): string | undefined {
  const d = source?.derived;
  if (!d) return undefined;
  return `${d.parent_source_id}/${runIdentity(d)}`;
}

/** "name · model", numbered when one parent was separated twice by the same model. */
function labels(entries: { id: string; parentName: string; modelId: string; parentId: string }[]) {
  const seen = new Map<string, number>();
  const out = new Map<string, string>();
  for (const e of entries) {
    const base = `${e.parentName} · ${e.modelId}`;
    const n = (seen.get(`${e.parentId}|${base}`) ?? 0) + 1;
    seen.set(`${e.parentId}|${base}`, n);
    out.set(e.id, n === 1 ? base : `${base} (${String(n)})`);
  }
  return out;
}

/** The groups on the timeline, in the order of their first track. */
export function deriveGroups(project: Shape): StemGroup[] {
  const sources = new Map(project.sources.map((s) => [s.id, s]));
  const clipsByTrack = new Map<string, Clip[]>();
  for (const clip of project.clips) {
    const list = clipsByTrack.get(clip.track_id) ?? [];
    list.push(clip);
    clipsByTrack.set(clip.track_id, list);
  }
  const groups = new Map<string, StemGroup>();
  const meta: { id: string; parentName: string; modelId: string; parentId: string }[] = [];
  for (const track of project.tracks) {
    const clips = clipsByTrack.get(track.id) ?? [];
    if (clips.length === 0) continue;
    const keys = new Set(clips.map((c) => runKey(sources.get(c.source_id))));
    const [key] = [...keys];
    if (keys.size !== 1 || key === undefined) continue;
    let group = groups.get(key);
    if (!group) {
      const derived = sources.get(clips[0]?.source_id ?? "")?.derived;
      if (!derived) continue;
      const parentName = sources.get(derived.parent_source_id)?.original_name ?? "removed source";
      group = {
        id: key,
        parentId: derived.parent_source_id,
        parentName,
        modelId: derived.model_id,
        label: "",
        trackIds: [],
        clipIds: [],
      };
      groups.set(key, group);
      meta.push({
        id: key,
        parentName,
        modelId: derived.model_id,
        parentId: derived.parent_source_id,
      });
    }
    group.trackIds.push(track.id);
    group.clipIds.push(...clips.map((c) => c.id));
  }
  const names = labels(meta);
  return [...groups.values()].map((g) => ({ ...g, label: names.get(g.id) ?? g.id }));
}

export type Row =
  { kind: "track"; track: Track } | { kind: "group"; group: StemGroup; tracks: Track[] };

/** Lane order: a group's tracks sit together, at the place of its first track. */
export function displayRows(tracks: readonly Track[], groups: readonly StemGroup[]): Row[] {
  const owner = new Map<string, StemGroup>();
  for (const g of groups) for (const id of g.trackIds) owner.set(id, g);
  const emitted = new Set<string>();
  const rows: Row[] = [];
  for (const track of tracks) {
    const group = owner.get(track.id);
    if (!group) {
      rows.push({ kind: "track", track });
    } else if (!emitted.has(group.id)) {
      emitted.add(group.id);
      const members = new Set(group.trackIds);
      rows.push({ kind: "group", group, tracks: tracks.filter((t) => members.has(t.id)) });
    }
  }
  return rows;
}

export interface StemRun {
  /** The provenance key of the run. */
  key: string;
  modelId: string;
  label: string;
  /** Every stem of the run, in project order. */
  stems: Source[];
  /** Those with no clip on the timeline yet. */
  unplaced: Source[];
}

/** The separation runs of one source, each with the stems still to be placed. */
export function stemRuns(project: Shape, parentId: string | undefined): StemRun[] {
  if (parentId === undefined) return [];
  const parent = project.sources.find((s) => s.id === parentId);
  const used = new Set(project.clips.map((c) => c.source_id));
  const runs = new Map<string, StemRun>();
  const meta: { id: string; parentName: string; modelId: string; parentId: string }[] = [];
  for (const source of project.sources) {
    const d = source.derived;
    if (d?.parent_source_id !== parentId) continue;
    const key = runIdentity(d);
    let run = runs.get(key);
    if (!run) {
      run = { key, modelId: d.model_id, label: "", stems: [], unplaced: [] };
      runs.set(key, run);
      meta.push({
        id: key,
        parentName: parent?.original_name ?? "source",
        modelId: d.model_id,
        parentId,
      });
    }
    run.stems.push(source);
    if (!used.has(source.id)) run.unplaced.push(source);
  }
  const names = labels(meta);
  return [...runs.values()].map((r) => ({ ...r, label: names.get(r.key) ?? r.key }));
}

export type PlaceAt = "playhead" | "start";

/** The sample the stems start at: the playhead, or the very start of the project. */
export function placementSample(mode: PlaceAt, playhead: number): number {
  return mode === "start" ? 0 : Math.max(0, Math.round(playhead));
}

export interface LicenseNote {
  testDouble: boolean;
  localOnly: boolean;
  reasons: string[];
}

/** What the engine says about the stems of a group, summarised for its header. */
export function licenseNote(group: StemGroup, project: Shape, stems: readonly Stem[]): LicenseNote {
  const clipSources = new Set(
    project.clips.filter((c) => group.clipIds.includes(c.id)).map((c) => c.source_id),
  );
  const members = stems.filter((s) => clipSources.has(s.id));
  const reasons = [...new Set(members.flatMap((s) => s.publishing_blockers))];
  return {
    testDouble: members.some((s) => s.test_double),
    localOnly: members.some((s) => !s.publishable),
    reasons,
  };
}

// --- collapse preference: local to this browser, per project, never written to the project ---

const KEY = "xsample.stemgroups.v1.";

export function loadCollapsed(projectId: string | undefined, storage?: Storage): Set<string> {
  if (projectId === undefined) return new Set();
  try {
    const raw = (storage ?? window.localStorage).getItem(KEY + projectId);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return new Set(
      Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === "string") : [],
    );
  } catch {
    return new Set(); // storage blocked or damaged: everything starts expanded
  }
}

export function saveCollapsed(
  projectId: string | undefined,
  collapsed: ReadonlySet<string>,
  storage?: Storage,
): void {
  if (projectId === undefined) return;
  try {
    (storage ?? window.localStorage).setItem(KEY + projectId, JSON.stringify([...collapsed]));
  } catch {
    // The preference is a convenience; losing it must never break the editor.
  }
}
