import type { ExportVerdict } from "../api/client";

// The two independent lines of the export check (S4i). Saving locally is always allowed;
// publishing is only ever described from the engine's model-license facts, never cleared here.

export type ExportTarget =
  { kind: "selection"; start: number; end: number } | { kind: "sample"; sampleId: string };

export function targetKey(t: ExportTarget): string {
  return t.kind === "sample" ? `sample/${t.sampleId}` : `sel/${String(t.start)}/${String(t.end)}`;
}

export interface VerdictLines {
  local: string;
  publishing: string;
  tone: "bad" | "info";
  reasons: string[];
  notes: string[];
}

export function verdictLines(v: ExportVerdict): VerdictLines {
  const local = "Save to this computer: allowed";
  if (v.empty) {
    return {
      local,
      publishing: "Publish commercially: nothing audible would be exported",
      tone: "info",
      reasons: [],
      notes: [],
    };
  }
  if (v.publishing.blocked) {
    return {
      local,
      publishing: "Publish commercially: blocked",
      tone: "bad",
      reasons: v.publishing.reasons,
      notes: v.publishing.unchecked,
    };
  }
  return {
    local,
    publishing: "Publish commercially: no model-license blocker found",
    tone: "info",
    reasons: [],
    notes: v.publishing.unchecked,
  };
}

/** What an export record says about its level, or undefined when nothing was clipped. */
export function clippingNote(
  subtype: string,
  output: Record<string, unknown> | undefined,
): string | undefined {
  const clipped = output?.clipped_samples;
  const peak = output?.peak;
  if (typeof clipped !== "number" || clipped <= 0) return undefined;
  const level = typeof peak === "number" ? ` (peak ${peak.toFixed(2)}, full scale is 1.00)` : "";
  return subtype === "FLOAT"
    ? `${String(clipped)} samples are above full scale${level}. A float file keeps them; players will clip.`
    : `${String(clipped)} samples were clipped${level}. Lower a track's gain and export again.`;
}
