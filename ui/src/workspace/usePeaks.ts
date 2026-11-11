import { useEffect, useState } from "react";

import type { EngineClient, Peaks } from "../api/client";
import { redactPaths } from "../separation/phase";
import { isAbort, peaksQueue } from "./peaksQueue";

interface Request {
  client: EngineClient;
  projectId: string;
  revision: number;
  sourceId: string;
  /** Source sample range and one column per pixel, as the peaks route takes them. */
  start: number;
  end: number;
  columns: number;
  /** False for audio the engine already reports as unusable: no request is made for it. */
  enabled: boolean;
}

export interface PeaksResult {
  /** Identifies what was asked; the data and the error belong to this key only. */
  key: string;
  peaks: Peaks | undefined;
  failure: string | undefined;
}

const DEBOUNCE_MS = 80;

/**
 * Waveform peaks for one clip's visible range. Results are tied to the exact request (project,
 * revision, source, range, columns): a result for anything else is never returned, so peaks of
 * another clip, zoom, revision or project cannot be drawn. A request is cancelled as soon as the
 * inputs change or the clip goes away, requests wait in a shared queue so only a few run at once,
 * and a cancelled request never reports a failure.
 */
export function usePeaks(r: Request): PeaksResult {
  const key = `${r.projectId}|${String(r.revision)}|${r.sourceId}|${String(r.start)}|${String(r.end)}|${String(r.columns)}`;
  const [result, setResult] = useState<{ key: string; peaks?: Peaks; failure?: string }>();
  const { client, sourceId, start, end, columns, enabled } = r;

  useEffect(() => {
    if (!enabled || columns < 1 || end <= start) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      peaksQueue
        .run(
          (signal) => client.peaks(sourceId, start, end, Math.min(columns, 8192), signal),
          controller.signal,
        )
        .then((peaks) => {
          if (!controller.signal.aborted) setResult({ key, peaks });
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted || isAbort(error)) return;
          setResult({
            key,
            failure: redactPaths(error instanceof Error ? error.message : "Waveform unavailable"),
          });
        });
    }, DEBOUNCE_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [client, key, sourceId, start, end, columns, enabled]);

  if (result?.key !== key) return { key, peaks: undefined, failure: undefined };
  return { key, peaks: result.peaks, failure: result.failure };
}
