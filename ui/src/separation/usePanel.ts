import { useCallback, useEffect, useState } from "react";

import type { EngineClient, SeparationModelList, Stem } from "../api/client";
import { redactPaths } from "./phase";
import type { Backend, Purpose } from "./options";

export interface ModelsState {
  status: "loading" | "ready" | "error";
  list: SeparationModelList | undefined;
  error: string | undefined;
  reload: () => void;
}

function describe(error: unknown): string {
  return redactPaths(error instanceof Error ? error.message : "The engine could not be reached.");
}

/**
 * The models the engine offers. Fetched once (and again on request), never polled: the list
 * only changes when the engine restarts with different settings. A failure is shown, not hidden.
 */
export function useSeparationModels(client: EngineClient): ModelsState {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<Omit<ModelsState, "reload">>({
    status: "loading",
    list: undefined,
    error: undefined,
  });

  useEffect(() => {
    let stopped = false;
    setState((s) => ({ ...s, status: s.list ? "ready" : "loading", error: undefined }));
    client
      .separationModels()
      .then((list) => {
        if (!stopped) setState({ status: "ready", list, error: undefined });
      })
      .catch((error: unknown) => {
        if (!stopped) setState((s) => ({ ...s, status: "error", error: describe(error) }));
      });
    return () => {
      stopped = true;
    };
  }, [client, attempt]);

  const reload = useCallback(() => {
    setAttempt((n) => n + 1);
  }, []);
  return { ...state, reload };
}

export interface Prefs {
  open: boolean;
  /** The source choice belongs to the project it was made in. */
  source: { projectId: string; id: string } | undefined;
  modelId: string | undefined;
  purpose: Purpose;
  backend: Backend;
}

export interface PanelPrefs extends Prefs {
  set: (patch: Partial<Prefs>) => void;
}

function startsOpen(): boolean {
  // Wide windows start with the panel open, narrow ones with it folded away.
  return typeof window.matchMedia !== "function" || window.matchMedia("(min-width: 961px)").matches;
}

/**
 * The panel's choices. They live above the project view, so closing a project or opening
 * another keeps the model, purpose and backend (each is checked against the engine's list again
 * on every render). The source choice is tied to its project and never carries over.
 */
export function useSeparationPrefs(): PanelPrefs {
  const [prefs, setPrefs] = useState<Prefs>(() => ({
    open: startsOpen(),
    source: undefined,
    modelId: undefined,
    purpose: "local_edit",
    backend: "cpu",
  }));
  const set = useCallback((patch: Partial<Prefs>) => {
    setPrefs((p) => ({ ...p, ...patch }));
  }, []);
  return { ...prefs, set };
}

export interface StemsState {
  stems: Stem[];
  error: string | undefined;
}

/**
 * The stems the project holds for one source. Re-read when the source, the project or
 * `refreshKey` (a promotion finished) changes. A result is shown only for the key it was
 * requested for, so an answer for another project or source is never displayed.
 */
export function useSourceStems(
  client: EngineClient,
  projectId: string | undefined,
  sourceId: string | undefined,
  refreshKey: string | undefined,
): StemsState {
  const key = projectId !== undefined && sourceId !== undefined ? `${projectId}/${sourceId}` : "";
  const [result, setResult] = useState<{ key: string; state: StemsState }>();

  useEffect(() => {
    if (key === "" || sourceId === undefined) return;
    let stopped = false;
    client
      .stems({ sourceId })
      .then((list) => {
        if (!stopped) setResult({ key, state: { stems: list.stems, error: undefined } });
      })
      .catch((error: unknown) => {
        if (!stopped) setResult({ key, state: { stems: [], error: describe(error) } });
      });
    return () => {
      stopped = true;
    };
  }, [client, key, sourceId, refreshKey]);

  return result?.key === key ? result.state : { stems: [], error: undefined };
}
