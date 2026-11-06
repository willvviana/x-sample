import type { SeparationJob } from "../api/client";

/**
 * Pure rules for following a separation to its real end. No React, no I/O, so every
 * transition can be tested without a browser.
 *
 * The engine's `phase` is the single source of truth. A job whose processing succeeded is
 * still unfinished while `phase` is `promotion_pending`: the stems are not in the project yet.
 */
export type SeparationPhase = SeparationJob["phase"];
export type Tone = "info" | "ok" | "warn" | "bad";

const TERMINAL: ReadonlySet<SeparationPhase> = new Set([
  "promoted",
  "discarded",
  "failed",
  "cancelled",
  "promotion_failed",
]);

// Order of the workflow. A snapshot may never move a job backwards (a slow response that
// arrives late must not turn "promoted" back into "processing").
const RANK: Record<SeparationPhase, number> = {
  processing: 0,
  promotion_pending: 1,
  promoted: 2,
  discarded: 2,
  failed: 2,
  cancelled: 2,
  promotion_failed: 2,
};

/** The whole workflow is over: a terminal phase AND the engine says it is complete. */
export function isTerminal(job: SeparationJob): boolean {
  return job.complete && TERMINAL.has(job.phase);
}

/** Cancellation is offered only while the worker can still be stopped, and only once. */
export function canCancel(job: SeparationJob): boolean {
  return job.phase === "processing" && (job.state === "queued" || job.state === "running");
}

export function isCancelling(job: SeparationJob): boolean {
  return job.phase === "processing" && job.state === "cancelling";
}

/**
 * Merge a freshly polled snapshot into what is already known. Terminal outcomes are final,
 * the phase never goes backwards and progress never decreases.
 */
export function advance(previous: SeparationJob | undefined, next: SeparationJob): SeparationJob {
  if (previous?.id !== next.id) return next;
  if (isTerminal(previous)) return previous;
  if (RANK[next.phase] < RANK[previous.phase]) return previous;
  if (next.progress < previous.progress && RANK[next.phase] === RANK[previous.phase]) {
    return { ...next, progress: previous.progress };
  }
  return next;
}

export function progressPercent(job: SeparationJob): number {
  if (job.phase !== "processing") return 100;
  return Math.round(Math.min(1, Math.max(0, job.progress)) * 100);
}

/** Milliseconds until the next poll; null when polling must stop. */
export function nextPollDelay(job: SeparationJob | undefined, failures: number): number | null {
  if (job && isTerminal(job)) return null;
  if (failures > 0) return Math.min(5000, 1000 * 2 ** (failures - 1));
  return job?.phase === "promotion_pending" ? 250 : 500;
}

const WINDOWS_PATH = /(?:[A-Za-z]:[\\/]|\\\\)[^\s"'<>|]*/g;
const POSIX_PATH = /(^|[\s("'])\/(?:[\w.-]+\/)+[\w.-]*/g;

/** Engine messages should carry no paths, but nothing the UI shows should ever contain one. */
export function redactPaths(text: string): string {
  return text.replace(WINDOWS_PATH, "[path]").replace(POSIX_PATH, "$1[path]");
}

function count(n: number, noun: string): string {
  return `${String(n)} ${noun}`;
}

/** What to tell the user. Only engine-provided reasons are repeated, never invented. */
export function phaseText(job: SeparationJob): string {
  switch (job.phase) {
    case "processing":
      if (job.state === "queued") return "Waiting to start…";
      if (job.state === "cancelling") return "Cancelling…";
      return `${job.message ?? "Separating"} · ${String(progressPercent(job))}%`;
    case "promotion_pending":
      return "Processing finished. Adding the stems to the project…";
    case "promoted": {
      const added = job.promotion.added.length + job.promotion.repaired.length;
      const there = job.promotion.existing.length;
      const parts = [count(added, "added")];
      if (there > 0) parts.push(count(there, "already there"));
      return `Stems added to the project (${parts.join(", ")}).`;
    }
    case "discarded":
      return redactPaths(
        job.promotion.error ??
          "The project was closed or changed before the stems were added; they were discarded.",
      );
    case "promotion_failed":
      return redactPaths(job.promotion.error ?? "The stems could not be added to the project.");
    case "failed":
      return redactPaths(job.error ?? "Separation failed.");
    case "cancelled":
      return "Cancelled. The project is unchanged.";
  }
}

export function phaseTone(job: SeparationJob): Tone {
  switch (job.phase) {
    case "processing":
    case "promotion_pending":
      return "info";
    case "promoted":
      return "ok";
    case "cancelled":
    case "discarded":
      return "warn";
    case "failed":
    case "promotion_failed":
      return "bad";
  }
}
