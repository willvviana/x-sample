import { useCallback, useEffect, useRef, useState } from "react";

import type { EngineClient, Stem } from "../api/client";
import { loadCollapsed, saveCollapsed } from "./groups";

interface Answer {
  projectId: string;
  revision: number;
  /** Order in which the reads were started; the later read of one revision wins. */
  seq: number;
  stems: Stem[];
}

/**
 * Every stem of the open project with the engine's licensing view, for the group headers.
 * Re-read whenever the project's revision changes, or `condition` does (the integrity of the
 * files can change without a new revision; callers pass a summary of the sources' status). Requests can overlap and finish in any order,
 * so an answer is applied only if its project is still the open one and no answer for a newer
 * revision of it was applied already. While a newer read is in flight the previous answer for the
 * same project stays (the licensing evidence of a stem never changes), so the badges do not blink;
 * an answer for another project is never shown. A failure keeps what is shown.
 */
export function useProjectStems(
  client: EngineClient,
  projectId: string | undefined,
  revision: number | undefined,
  condition = "",
): readonly Stem[] {
  const [answer, setAnswer] = useState<Answer>();
  const started = useRef(0);
  const open = useRef(projectId);
  useEffect(() => {
    open.current = projectId;
  }, [projectId]);

  useEffect(() => {
    if (projectId === undefined || revision === undefined) return;
    started.current += 1;
    const seq = started.current;
    const apply = (stems: Stem[] | undefined) => {
      setAnswer((prev) => {
        if (open.current !== projectId) return prev;
        const same = prev?.projectId === projectId;
        if (same && (prev.revision > revision || (prev.revision === revision && prev.seq > seq))) {
          return prev;
        }
        if (stems === undefined) return same ? prev : { projectId, revision, seq, stems: [] };
        return { projectId, revision, seq, stems };
      });
    };
    client
      .stems()
      .then((list) => {
        apply(list.stems);
      })
      .catch(() => {
        apply(undefined);
      });
  }, [client, projectId, revision, condition]);

  return answer && answer.projectId === projectId ? answer.stems : [];
}

export interface GroupCollapse {
  collapsed: ReadonlySet<string>;
  toggle: (groupId: string) => void;
}

/**
 * Which groups are folded, remembered in this browser per project. It is read again whenever
 * another project is opened, so one project's choices never leak into another, and it is never
 * part of the project manifest.
 */
export function useGroupCollapse(projectId: string | undefined): GroupCollapse {
  const [state, setState] = useState(() => ({
    projectId,
    set: loadCollapsed(projectId),
  }));
  const current = state.projectId === projectId ? state.set : loadCollapsed(projectId);

  const toggle = useCallback(
    (groupId: string) => {
      const base = state.projectId === projectId ? state.set : loadCollapsed(projectId);
      const next = new Set(base);
      if (next.has(groupId)) next.delete(groupId);
      else next.add(groupId);
      saveCollapsed(projectId, next);
      setState({ projectId, set: next });
    },
    [projectId, state],
  );

  return { collapsed: current, toggle };
}
