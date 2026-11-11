import { useEffect, useState } from "react";

import { ApiError, type EngineClient } from "../api/client";
import { redactPaths } from "../separation/phase";

/**
 * Asks the engine whether the timeline can be mixed, for the one case the project view cannot
 * decide (an original that needs a rebuild: its media may be gone, or only its peaks). The probe is
 * a one-sample preview, so the answer is the engine's own and nothing is guessed. Returns the
 * engine's refusal text, or undefined when it can mix (or the probe could not be made: the real
 * Play then asks again and shows whatever the engine says). An answer is used only for the project,
 * revision and file state it was asked for.
 */
export function usePlayable(
  client: EngineClient,
  projectId: string | undefined,
  revision: number | undefined,
  condition: string | undefined,
  needed: boolean,
): string | undefined {
  const key = `${projectId ?? ""}|${String(revision ?? "")}|${condition ?? ""}`;
  const [answer, setAnswer] = useState<{ key: string; refusal: string | undefined }>();

  useEffect(() => {
    if (!needed) return;
    let stopped = false;
    client
      .renderMix(0, 1)
      .then(() => {
        if (!stopped) setAnswer({ key, refusal: undefined });
      })
      .catch((error: unknown) => {
        if (stopped) return;
        const refused = error instanceof ApiError && error.status >= 400 && error.status < 500;
        setAnswer({ key, refusal: refused ? redactPaths(error.message) : undefined });
      });
    return () => {
      stopped = true;
    };
  }, [client, key, needed]);

  return needed && answer?.key === key ? answer.refusal : undefined;
}
