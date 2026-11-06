import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, type EngineClient, type Job, type SeparationJob } from "../api/client";
import {
  advance,
  canCancel as jobCanCancel,
  isCancelling,
  isTerminal,
  nextPollDelay,
  redactPaths,
} from "./phase";

export type Connection = "ok" | "retrying" | "lost";

export interface SeparationController {
  job: SeparationJob | undefined;
  /** The engine's note about the model, for example that a test double does not separate. */
  modelNote: string | undefined;
  connection: Connection;
  cancelling: boolean;
  /** An error from the last action (cancel); never from polling. */
  actionError: string | undefined;
  canCancel: boolean;
  /** Only after a terminal outcome, or when the engine no longer knows the job. */
  canDismiss: boolean;
  /** Follow a job by id. Used when a job is discovered and, from S4b, when one is started. */
  track: (jobId: string) => void;
  cancel: () => void;
  dismiss: () => void;
}

interface Tracked {
  id: string;
  projectId: string;
}

const ACTIVE = new Set<Job["state"]>(["queued", "running", "cancelling"]);

/** A separation the UI should be following: still running, or finished but not yet promoted. */
function followable(job: Job): boolean {
  if (job.kind !== "separate_audio") return false;
  if (ACTIVE.has(job.state)) return true;
  const phase = job.result?.phase;
  return job.state === "succeeded" && phase === "promotion_pending";
}

/**
 * Follows one separation workflow of the open project.
 *
 * - Polling runs only while a job is tracked and not terminal; an idle editor makes no
 *   separation requests. Jobs are discovered from the job list the workspace already polls, so
 *   a job that starts and finishes between two polls is never seen running. S4b avoids that by
 *   calling `track(jobId)` right after it starts a job.
 * - It stops at a terminal outcome, on unmount, and when another project is opened.
 *   While no project is open the job keeps being followed, so reopening the same project can
 *   report what happened (for example that the stems were discarded).
 * - A response that arrives after the job was replaced, dismissed or the project changed is
 *   ignored (each poll loop is tied to its effect and its `cancelled` flag).
 */
export function useSeparation(
  client: EngineClient,
  projectId: string | undefined,
  jobs: readonly Job[],
  onPromoted: () => void,
): SeparationController {
  const [tracked, setTracked] = useState<Tracked>();
  const [job, setJob] = useState<SeparationJob>();
  const [connection, setConnection] = useState<Connection>("ok");
  const [cancelRequested, setCancelRequested] = useState(false);
  const [actionError, setActionError] = useState<string>();
  const [modelNote, setModelNote] = useState<string>();

  const cancelSent = useRef(false);
  const ignored = useRef(new Set<string>());
  const notes = useRef(new Map<string, string | null>());
  const promotedHandled = useRef(new Set<string>());
  const onPromotedRef = useRef(onPromoted);
  useEffect(() => {
    onPromotedRef.current = onPromoted;
  }, [onPromoted]);

  const reset = useCallback(() => {
    cancelSent.current = false;
    setTracked(undefined);
    setJob(undefined);
    setConnection("ok");
    setCancelRequested(false);
    setActionError(undefined);
    setModelNote(undefined);
  }, []);

  const track = useCallback(
    (jobId: string) => {
      if (projectId === undefined) return;
      cancelSent.current = false;
      setJob(undefined);
      setConnection("ok");
      setCancelRequested(false);
      setActionError(undefined);
      setTracked({ id: jobId, projectId });
    },
    [projectId],
  );

  // A different project was opened: whatever was being followed is not its business.
  useEffect(() => {
    if (tracked && projectId !== undefined && tracked.projectId !== projectId) reset();
  }, [projectId, tracked, reset]);

  // Discover a running separation (started by the panel in S4b, another tab or before a reload).
  const settled = job !== undefined && isTerminal(job);
  useEffect(() => {
    if (projectId === undefined || (tracked && !settled)) return;
    const candidate = jobs
      .filter((j) => followable(j) && j.id !== tracked?.id && !ignored.current.has(j.id))
      .sort((a, b) => b.created_at - a.created_at)[0];
    if (candidate) track(candidate.id);
  }, [jobs, tracked, settled, projectId, track]);

  // The poll loop for the tracked job.
  const trackedId = tracked?.id;
  useEffect(() => {
    if (trackedId === undefined) return;
    let stopped = false;
    let timer: number | undefined;
    let failures = 0;
    let last: SeparationJob | undefined;

    const tick = async () => {
      try {
        const next = await client.separationJob(trackedId);
        if (stopped) return;
        failures = 0;
        setConnection("ok");
        last = advance(last, next);
        setJob(last);
        if (last.phase === "promoted" && !promotedHandled.current.has(last.id)) {
          promotedHandled.current.add(last.id);
          onPromotedRef.current();
        }
      } catch (error) {
        if (stopped) return;
        if (error instanceof ApiError && (error.status === 404 || error.status === 401)) {
          ignored.current.add(trackedId);
          if (last === undefined) {
            // Never seen: the job belongs to another project. It is not ours to show.
            setTracked(undefined);
          } else {
            // We were following it and the engine no longer knows it (for example a restart).
            setConnection("lost");
          }
          return;
        }
        failures += 1;
        setConnection("retrying");
      }
      const delay = nextPollDelay(last, failures);
      if (delay !== null) timer = window.setTimeout(() => void tick(), delay);
    };
    void tick();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [client, trackedId]);

  // The engine's note about the model, fetched once per model and only while a job is shown.
  const modelId = job?.model_id;
  useEffect(() => {
    if (modelId === undefined) return;
    const known = notes.current.get(modelId);
    if (known !== undefined) {
      setModelNote(known ?? undefined);
      return;
    }
    let stopped = false;
    client
      .separationModels()
      .then((list) => {
        if (stopped) return;
        const note = list.models.find((m) => m.id === modelId)?.note ?? null;
        notes.current.set(modelId, note);
        setModelNote(note ?? undefined);
      })
      .catch(() => {
        // The note is optional context; the status itself does not depend on it.
      });
    return () => {
      stopped = true;
    };
  }, [client, modelId]);

  const canCancel =
    job !== undefined && jobCanCancel(job) && !cancelRequested && connection !== "lost";

  const cancel = useCallback(() => {
    if (!tracked || !job || !jobCanCancel(job) || cancelSent.current) return;
    cancelSent.current = true; // a second click while the request is in flight does nothing
    setCancelRequested(true);
    setActionError(undefined);
    const id = tracked.id;
    client.cancelJob(id).catch((error: unknown) => {
      if (tracked.id !== id) return;
      cancelSent.current = false;
      setCancelRequested(false);
      setActionError(
        redactPaths(error instanceof Error ? error.message : "Cancelling failed. Try again."),
      );
    });
  }, [client, job, tracked]);

  const canDismiss = settled || connection === "lost";

  const dismiss = useCallback(() => {
    if (!canDismiss) return;
    if (tracked) ignored.current.add(tracked.id);
    reset();
  }, [canDismiss, reset, tracked]);

  return {
    job,
    modelNote,
    connection,
    cancelling: cancelRequested || (job !== undefined && isCancelling(job)),
    actionError,
    canCancel,
    canDismiss,
    track,
    cancel,
    dismiss,
  };
}
