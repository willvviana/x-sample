import type { Clip, ProjectView, Stem } from "../api/client";

/**
 * What the engine says about the audio behind a clip, as the timeline presents it. The states are
 * the engine's own (`sources[].status` in the project view and `integrity` in the stem listing);
 * nothing here checks files or invents a state. The cheap status does not notice a stem whose
 * content changed but whose size did not: that case is only caught by the engine when it renders,
 * and its refusal text is shown as the playback error.
 */
export type HealthState = "ok" | "missing" | "damaged" | "needs_rebuild";

export interface Health {
  state: HealthState;
  /** The engine's own wording of the problem, when it gave one. */
  detail?: string;
}

type Source = ProjectView["sources"][number];

const OK: Health = { state: "ok" };

/**
 * `needs_rebuild`: the decoded media or its peaks are gone. `damaged` and a missing file apply to
 * stems, whose file is the media itself; for an imported original a missing file only prevents a
 * rebuild (the engine still mixes the decoded media), so it is not a problem here.
 */
export function sourceHealth(source: Source | undefined, stem?: Stem): Health {
  if (!source) return OK;
  let state: HealthState = "ok";
  if (source.status === "needs_rebuild") state = "needs_rebuild";
  else if (source.status === "damaged") state = "damaged";
  else if (source.status === "missing_original" && source.derived) state = "missing";
  if (state === "ok") return OK;
  const detail = stem?.integrity.status === state ? stem.integrity.detail : undefined;
  return detail ? { state, detail } : { state };
}

/** Health of every source of the project, by source id. */
export function healthMap(
  project: Pick<ProjectView, "sources">,
  stems: readonly Stem[],
): ReadonlyMap<string, Health> {
  const byId = new Map(stems.map((s) => [s.id, s]));
  return new Map(project.sources.map((s) => [s.id, sourceHealth(s, byId.get(s.id))]));
}

/** Clips the engine would mix: not on a muted track, and only soloed tracks when any is soloed. */
export function audibleClips(project: Pick<ProjectView, "tracks" | "clips">): Clip[] {
  const soloing = project.tracks.some((t) => t.solo);
  const audible = new Set(
    project.tracks.filter((t) => !t.muted && (t.solo || !soloing)).map((t) => t.id),
  );
  return project.clips.filter((c) => audible.has(c.track_id));
}

export interface Unusable {
  sourceId: string;
  name: string;
  health: Health;
}

/** Whether the engine will refuse to mix audio in this state. */
export type PlaybackImpact = "blocks" | "allows" | "unknown";

/**
 * `missing` and `damaged` audio is refused by the engine. `needs_rebuild` is not always a refusal:
 * the engine reports it both when the decoded media is gone (it cannot mix) and when only the
 * waveform peaks cache is gone (it mixes as usual). For a stem the two can be told apart: its media
 * *is* the stem file, and the status is only `needs_rebuild` after that file was found present and
 * of the right size, so only the peaks are missing. For an imported original the view cannot say,
 * so it is `unknown` and the engine is asked (see `usePlayable`).
 */
export function playbackImpact(source: Source | undefined, health: Health): PlaybackImpact {
  if (health.state === "ok") return "allows";
  if (health.state !== "needs_rebuild") return "blocks";
  return source?.derived && source.media ? "allows" : "unknown";
}

export interface PlaybackAssessment {
  /** Audio an audible clip uses and the engine will certainly refuse. */
  blocking: Unusable[];
  /** Audio whose state alone does not say whether the engine can mix it. */
  uncertain: Unusable[];
  /** Audio that mixes fine but whose waveform data must be rebuilt. */
  rebuildOnly: Unusable[];
}

/**
 * Sorts the sources that audible clips use into those that stop playback, those that might, and
 * those that only lack waveform data. A damaged source that no clip uses, or only a muted track
 * uses, is none of them.
 */
export function assessPlayback(
  project: Pick<ProjectView, "tracks" | "clips" | "sources">,
  health: ReadonlyMap<string, Health>,
): PlaybackAssessment {
  const byId = new Map(project.sources.map((s) => [s.id, s]));
  const seen = new Set<string>();
  const out: PlaybackAssessment = { blocking: [], uncertain: [], rebuildOnly: [] };
  for (const clip of audibleClips(project)) {
    const h = health.get(clip.source_id);
    if (!h || h.state === "ok" || seen.has(clip.source_id)) continue;
    seen.add(clip.source_id);
    const source = byId.get(clip.source_id);
    const item = { sourceId: clip.source_id, name: source?.original_name ?? "audio", health: h };
    const impact = playbackImpact(source, h);
    if (impact === "blocks") out.blocking.push(item);
    else if (impact === "unknown") out.uncertain.push(item);
    else out.rebuildOnly.push(item);
  }
  return out;
}

const LABELS: Record<Exclude<HealthState, "ok">, string> = {
  missing: "Missing",
  damaged: "Damaged",
  needs_rebuild: "Rebuild needed",
};

export function stateLabel(state: Exclude<HealthState, "ok">): string {
  return LABELS[state];
}

/** The engine's own wording when it gave one ("Damaged (its size changed)"), else the label. */
export function describe(health: Health): string {
  if (health.state === "ok") return "";
  const detail = health.detail?.trim();
  return detail ? detail.charAt(0).toUpperCase() + detail.slice(1) : LABELS[health.state];
}
