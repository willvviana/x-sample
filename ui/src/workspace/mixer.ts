import type { ProjectView } from "../api/client";

// Mixer rules as the engine implements them (engine `ops.mix_plan`). The page only shows them and
// sends changes; the engine decides what is audible and renders both preview and export.
//   audible = not muted AND (soloed OR nothing is soloed)
// Solo does NOT override mute: a muted track that is also soloed is silent, and it still counts as
// a solo, so the tracks that are not soloed stay silent too.

export type Track = ProjectView["tracks"][number];
/** A track's whole effect chain (the engine's `Effects`, with every field present). */
export interface Effects {
  eq: { low_db: number; mid_db: number; high_db: number };
  compressor: { enabled: boolean; threshold_db: number; ratio: number; makeup_db: number };
  delay: { mix: number; time_ms: number; feedback: number };
  reverb: { mix: number; size: number };
}
export interface MixPatch {
  muted?: boolean;
  solo?: boolean;
  gain?: number;
  pan?: number;
  effects?: Effects;
}

/** The mixer queue's id for the master gain (sent to its own route, not a track). */
export const MASTER = "__master__";

export const NEUTRAL_EFFECTS: Effects = {
  eq: { low_db: 0, mid_db: 0, high_db: 0 },
  compressor: { enabled: false, threshold_db: -18, ratio: 3, makeup_db: 0 },
  delay: { mix: 0, time_ms: 350, feedback: 0.35 },
  reverb: { mix: 0, size: 0.5 },
};

export function formatPan(pan: number): string {
  const amount = Math.round(Math.abs(pan) * 100);
  if (amount === 0) return "centre";
  return `${amount.toString()}% ${pan < 0 ? "left" : "right"}`;
}

export const MIN_DB = -60; // the slider's lowest position means gain 0 (silence)
export const SLIDER_MAX_DB = 12; // the engine accepts up to x4 (+12.04 dB); the slider stops at +12
export const MAX_GAIN = 4;

export function gainToDb(gain: number): number {
  return gain <= 0 ? -Infinity : 20 * Math.log10(gain);
}

export function dbToGain(db: number): number {
  if (db <= MIN_DB) return 0;
  return Math.min(MAX_GAIN, 10 ** (db / 20));
}

/** Slider position (half-decibel steps) for a gain; the readout still shows the true gain. */
export function sliderValue(gain: number): number {
  const db = gainToDb(gain);
  if (!Number.isFinite(db) || db <= MIN_DB) return MIN_DB;
  return Math.min(SLIDER_MAX_DB, Math.round(db * 2) / 2);
}

export function formatDb(gain: number): string {
  if (gain <= 0) return "−∞ dB (silent)";
  const db = gainToDb(gain);
  const rounded = Math.round(db * 10) / 10;
  if (rounded === 0) return "0.0 dB";
  return `${rounded > 0 ? "+" : "−"}${Math.abs(rounded).toFixed(1)} dB`;
}

export function isAudible(track: Track, anySolo: boolean): boolean {
  return !track.muted && (track.solo || !anySolo);
}

export interface MixSummary {
  soloed: string[];
  muted: string[];
  silent: string[];
  text: string;
}

export function mixSummary(tracks: readonly Track[]): MixSummary {
  const anySolo = tracks.some((t) => t.solo);
  const soloed = tracks.filter((t) => t.solo).map((t) => t.name);
  const muted = tracks.filter((t) => t.muted).map((t) => t.name);
  const silent = tracks.filter((t) => !isAudible(t, anySolo)).map((t) => t.name);
  const parts: string[] = [];
  if (anySolo) {
    parts.push(`Solo: ${soloed.join(", ")}. Tracks that are not soloed are silent.`);
  }
  if (muted.length > 0) {
    parts.push(`Muted: ${muted.join(", ")}.`);
    const both = tracks.filter((t) => t.muted && t.solo).map((t) => t.name);
    if (both.length > 0) {
      parts.push(`${both.join(", ")} is soloed but muted, so it is silent: mute wins over solo.`);
    }
  }
  if (tracks.length > 0 && silent.length === tracks.length) parts.push("No track is audible.");
  if (parts.length === 0) parts.push("All tracks are audible.");
  return { soloed, muted, silent, text: parts.join(" ") };
}

type Send = (trackId: string, patch: MixPatch) => Promise<{ revision: number }>;

/**
 * Sends track changes to the engine one request at a time, in the order they were made.
 *
 * Changes to the same track that are still waiting are merged (the latest value of each field
 * wins), so dragging a slider sends a few requests, not one per pixel, and the engine's last
 * state is always the user's last action. `idle()` resolves when nothing is waiting or in flight,
 * which is what a preview waits for before asking the engine to render, so it never mixes a state
 * the user has already changed.
 */
export class MixQueue {
  private waiting = new Map<string, MixPatch>();
  private inflight: { trackId: string; patch: MixPatch } | undefined;
  private closed = false;
  private idleWaiters: (() => void)[] = [];

  constructor(
    private readonly send: Send,
    private readonly onChange: () => void,
    private readonly onSent: (trackId: string, patch: MixPatch, revision: number) => void,
    private readonly onError: (message: string) => void,
  ) {}

  set(trackId: string, patch: MixPatch): void {
    if (this.closed) return;
    this.waiting.set(trackId, { ...this.waiting.get(trackId), ...patch });
    this.onChange();
    void this.pump();
  }

  /** What was asked for and is not confirmed yet, per track (waiting values win over in-flight). */
  pending(): Map<string, MixPatch> {
    const out = new Map<string, MixPatch>();
    if (this.inflight) out.set(this.inflight.trackId, { ...this.inflight.patch });
    for (const [id, patch] of this.waiting) out.set(id, { ...out.get(id), ...patch });
    return out;
  }

  idle(): Promise<void> {
    if (this.closed || (!this.inflight && this.waiting.size === 0)) return Promise.resolve();
    return new Promise((resolve) => this.idleWaiters.push(resolve));
  }

  /** Drops everything not yet sent (the project was left); a request already sent finishes. */
  close(): void {
    this.closed = true;
    this.waiting.clear();
    this.flushIdle();
  }

  // `close()` can run while a request is in flight; a method keeps the compiler from assuming
  // the flag is still false after an await.
  private isClosed(): boolean {
    return this.closed;
  }

  private flushIdle(): void {
    const waiters = this.idleWaiters;
    this.idleWaiters = [];
    for (const resolve of waiters) resolve();
  }

  private async pump(): Promise<void> {
    if (this.inflight || this.closed) return;
    const next = this.waiting.entries().next();
    if (next.done) return;
    const [trackId, patch] = next.value;
    this.waiting.delete(trackId);
    this.inflight = { trackId, patch };
    try {
      const view = await this.send(trackId, patch);
      if (!this.isClosed()) this.onSent(trackId, patch, view.revision);
    } catch (err) {
      if (!this.isClosed()) this.onError(err instanceof Error ? err.message : String(err));
    } finally {
      this.inflight = undefined;
      this.onChange();
      if (this.waiting.size > 0 && !this.isClosed()) void this.pump();
      else this.flushIdle();
    }
  }
}

/** The server's tracks with the changes that are still on their way laid over them. */
export function overlayTracks(
  tracks: readonly Track[],
  layers: readonly ReadonlyMap<string, MixPatch>[],
): Track[] {
  return tracks.map((track) => {
    let merged: Track = track;
    for (const layer of layers) {
      const patch = layer.get(track.id);
      if (patch) merged = { ...merged, ...patch };
    }
    return merged;
  });
}

/** The track's effects with the engine's defaults for anything it did not send. */
export function effectsOf(track: Pick<Track, "effects">): Effects {
  const fx = track.effects;
  return {
    eq: { ...NEUTRAL_EFFECTS.eq, ...fx?.eq },
    compressor: { ...NEUTRAL_EFFECTS.compressor, ...fx?.compressor },
    delay: { ...NEUTRAL_EFFECTS.delay, ...fx?.delay },
    reverb: { ...NEUTRAL_EFFECTS.reverb, ...fx?.reverb },
  };
}

/** One line that says which effects of a track are switched on. */
export function effectsSummary(fx: Effects): string {
  const on: string[] = [];
  if (fx.eq.low_db !== 0 || fx.eq.mid_db !== 0 || fx.eq.high_db !== 0) on.push("EQ");
  if (fx.compressor.enabled) on.push("compressor");
  if (fx.delay.mix > 0) on.push("delay");
  if (fx.reverb.mix > 0) on.push("reverb");
  return on.length === 0 ? "Effects: none" : `Effects: ${on.join(", ")}`;
}
