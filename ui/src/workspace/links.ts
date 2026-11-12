// Which clips an edit applies to (ADR-0023). The engine decides; this only describes it.

export interface LinkClip {
  id: string;
  track_id: string;
  timeline_start: number;
  duration: number;
  link_id?: string | null;
}

/** The other clips linked to `clip` (empty when it is not linked). */
export function linkedWith(clips: readonly LinkClip[], clip: LinkClip): LinkClip[] {
  if (clip.link_id == null) return [];
  return clips.filter((c) => c.link_id === clip.link_id && c.id !== clip.id);
}

/**
 * Unlinked clips that could be linked with `clip`: on other tracks, one per track, covering the
 * same timeline range. This is the engine's rule for a link.
 */
export function linkCandidates(clips: readonly LinkClip[], clip: LinkClip): LinkClip[] {
  if (clip.link_id != null) return [];
  const tracks = new Set([clip.track_id]);
  const out: LinkClip[] = [];
  for (const c of clips) {
    if (
      c.id !== clip.id &&
      c.link_id == null &&
      c.timeline_start === clip.timeline_start &&
      c.duration === clip.duration &&
      !tracks.has(c.track_id)
    ) {
      tracks.add(c.track_id);
      out.push(c);
    }
  }
  return out;
}

/** True when `at` cuts the clip into two non-empty parts. */
export function canSplit(clip: LinkClip, at: number): boolean {
  return at > clip.timeline_start && at < clip.timeline_start + clip.duration;
}
