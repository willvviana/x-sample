import { formatDuration } from "./time";

export interface PreviewWindow {
  /** Shown when the preview is shorter than what was asked for. */
  note: string | undefined;
  /** Where the playhead goes when this window ends, so Play continues; undefined: stay. */
  continueAt: number | undefined;
}

/**
 * The engine renders at most `limitSeconds` per preview. `start..end` is what will play and
 * `wanted` is where the user asked playback to stop (the selection end or the end of the audio).
 */
export function previewWindow(
  start: number,
  end: number,
  wanted: number,
  rate: number,
  limitSeconds: number,
  hasSelection: boolean,
): PreviewWindow {
  if (end >= wanted) return { note: undefined, continueAt: undefined };
  const range = `${formatDuration(start, rate)} to ${formatDuration(end, rate)} of ${formatDuration(wanted, rate)}`;
  const limit = `Previews are limited to ${String(limitSeconds)} seconds`;
  if (hasSelection) {
    return {
      note: `${limit}: playing ${range}. Select a shorter range to hear the rest. Export is not limited.`,
      continueAt: undefined,
    };
  }
  return {
    note: `${limit}: playing ${range}. Press Play again when it ends to continue from there. Export is not limited.`,
    continueAt: end,
  };
}
