import { useEffect, useState } from "react";

import type { EngineClient, ExportVerdict } from "../api/client";
import { targetKey, verdictLines, type ExportTarget } from "./exportVerdict";

interface Props {
  client: EngineClient;
  target: ExportTarget;
  /** Changes whenever the project does, so the check is read again. */
  revision: number;
}

/** The engine's export check: local saving and publishing are two independent lines. */
export function ExportVerdictNote({ client, target, revision }: Props) {
  const key = `${targetKey(target)}@${String(revision)}`;
  const [result, setResult] = useState<{ key: string; verdict?: ExportVerdict; error?: string }>();

  useEffect(() => {
    let stopped = false;
    // A selection changes many times while it is dragged; ask once it rests.
    const timer = setTimeout(() => {
      client
        .exportVerdict(target)
        .then((verdict) => {
          if (!stopped) setResult({ key, verdict });
        })
        .catch((error: unknown) => {
          if (!stopped) {
            setResult({ key, error: error instanceof Error ? error.message : String(error) });
          }
        });
    }, 200);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
    // `key` covers the target and the revision.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, key]);

  if (result?.key !== key) return null;
  if (result.error !== undefined || !result.verdict) {
    return (
      <p className="small muted" data-testid="export-verdict-error">
        Export check unavailable: {result.error ?? "no answer"}
      </p>
    );
  }
  const lines = verdictLines(result.verdict);
  return (
    <div className="export-verdict small" data-testid="export-verdict">
      <p data-testid="verdict-local">{lines.local}</p>
      <p className={lines.tone === "bad" ? "verdict-bad" : ""} data-testid="verdict-publishing">
        {lines.publishing}
      </p>
      {lines.reasons.length > 0 && (
        <ul data-testid="verdict-reasons">
          {lines.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
      {lines.notes.map((n) => (
        <p key={n} className="muted" data-testid="verdict-note">
          {n}
        </p>
      ))}
    </div>
  );
}
