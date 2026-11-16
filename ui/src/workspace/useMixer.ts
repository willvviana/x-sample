import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { EngineClient, ProjectView } from "../api/client";
import { MASTER, MixQueue, overlayTracks, type MixPatch } from "./mixer";

interface Settled {
  patch: MixPatch;
  revision: number;
}

export interface Mixer {
  /** The project with unconfirmed mixer changes laid over the engine's tracks. */
  project: ProjectView | undefined;
  set: (trackId: string, patch: MixPatch) => void;
  /** Resolves when every change the user made has reached the engine. */
  idle: () => Promise<void>;
}

/**
 * Mute, solo, gain, pan, effect and master-gain edits for the open project.
 *
 * The page shows a change at once and keeps showing it until the engine's project (polled) has
 * caught up with the revision that included it, so a poll that was already in flight cannot flip a
 * control back. The queue belongs to one project; leaving it discards what was not sent.
 */
export function useMixer(
  client: EngineClient,
  server: ProjectView | undefined,
  refresh: () => void,
  report: (message: string) => void,
): Mixer {
  const projectId = server?.id;
  const [version, setVersion] = useState(0);
  const settled = useRef(new Map<string, Settled>());
  const queue = useRef<MixQueue>(undefined);
  const refreshRef = useRef(refresh);
  const reportRef = useRef(report);
  useEffect(() => {
    refreshRef.current = refresh;
    reportRef.current = report;
  }, [refresh, report]);

  useEffect(() => {
    if (!projectId) return;
    settled.current = new Map();
    const q = new MixQueue(
      (trackId, patch) =>
        trackId === MASTER ? client.setMaster(patch.gain ?? 1) : client.patchTrack(trackId, patch),
      () => {
        setVersion((v) => v + 1);
      },
      (trackId, patch, revision) => {
        settled.current.set(trackId, {
          patch: { ...settled.current.get(trackId)?.patch, ...patch },
          revision,
        });
        refreshRef.current();
      },
      (message) => {
        reportRef.current(message);
        refreshRef.current();
      },
    );
    queue.current = q;
    return () => {
      q.close();
      if (queue.current === q) queue.current = undefined;
    };
  }, [client, projectId]);

  const set = useCallback((trackId: string, patch: MixPatch) => {
    queue.current?.set(trackId, patch);
  }, []);
  const idle = useCallback(() => queue.current?.idle() ?? Promise.resolve(), []);

  const project = useMemo(() => {
    if (!server) return undefined;
    const layers: Map<string, MixPatch>[] = [];
    const confirmed = new Map<string, MixPatch>();
    for (const [id, s] of settled.current) {
      if (server.revision < s.revision) confirmed.set(id, s.patch);
      else settled.current.delete(id);
    }
    layers.push(confirmed, queue.current?.pending() ?? new Map<string, MixPatch>());
    if (layers.every((l) => l.size === 0)) return server;
    let master = server.master;
    for (const layer of layers) {
      const gain = layer.get(MASTER)?.gain;
      if (gain !== undefined) master = { gain };
    }
    return { ...server, tracks: overlayTracks(server.tracks, layers), master };
    // `version` changes whenever the queue does; the queue itself is not React state.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [server, version]);

  return { project, set, idle };
}
