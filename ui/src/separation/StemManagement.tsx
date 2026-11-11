import { useState } from "react";

import type { EngineClient, Stem } from "../api/client";
import { redactPaths } from "./phase";
import { StemProvenance } from "./StemProvenance";

interface Props {
  client: EngineClient;
  stems: readonly Stem[];
  sourceId: string;
  /** Called after the project changed (a stem was removed), so it is read again. */
  onChanged: () => void;
}

/**
 * The stems of one source with Remove and Verify. Remove only edits the manifest: the engine
 * refuses (409) while anything uses the stem and says what, and no file is deleted. Verify asks
 * the engine to re-hash the stem files; its answer replaces the listing until the next re-read.
 */
export function StemManagement({ client, stems, sourceId, onChanged }: Props) {
  const [verified, setVerified] = useState<{ stems: readonly Stem[]; of: readonly Stem[] }>();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ tone: "ok" | "bad"; text: string }>();

  // A verification answers for the listing it was made from; a newer listing replaces it.
  const shown = verified?.of === stems ? verified.stems : stems;

  const verify = () => {
    setBusy(true);
    setMessage(undefined);
    client
      .stems({ sourceId, verify: true })
      .then((list) => {
        setVerified({ stems: list.stems, of: stems });
        const damaged = list.stems.filter((s) => s.integrity.status !== "ok").length;
        setMessage(
          damaged === 0
            ? { tone: "ok", text: "Verified: every stem file matches its recorded checksum." }
            : {
                tone: "bad",
                text: `Verified: ${String(damaged)} stem file(s) damaged or missing.`,
              },
        );
      })
      .catch((error: unknown) => {
        setMessage({ tone: "bad", text: describe(error, "Verification failed.") });
      })
      .finally(() => {
        setBusy(false);
      });
  };

  const remove = (stem: Stem) => {
    setBusy(true);
    setMessage(undefined);
    client
      .removeStem(stem.id)
      .then(() => {
        setMessage({
          tone: "ok",
          text: `Removed ${stem.name} from the project. Its files stay on disk.`,
        });
        onChanged();
      })
      .catch((error: unknown) => {
        setMessage({
          tone: "bad",
          text: describe(error, `Could not remove ${stem.name}.`),
        });
      })
      .finally(() => {
        setBusy(false);
      });
  };

  return (
    <>
      {shown.length > 0 && (
        <p>
          <button type="button" disabled={busy} onClick={verify} data-testid="stems-verify">
            Verify stem files
          </button>
        </p>
      )}
      {message && (
        <p
          className={`notice ${message.tone}`}
          role={message.tone === "bad" ? "alert" : "status"}
          data-testid="stems-message"
        >
          {message.text}
        </p>
      )}
      <ul className="sep-stems">
        {shown.map((stem) => (
          <li key={stem.id} data-testid="separation-stem">
            <strong>{stem.name}</strong>
            <StemProvenance stem={stem} />
            {!stem.removable && (
              <p className="small muted" data-testid={`stem-usage-${stem.id}`}>
                Still used by {usedBy(stem)}.
              </p>
            )}
            <button
              type="button"
              disabled={busy || !stem.removable}
              onClick={() => {
                remove(stem);
              }}
              title={
                stem.removable
                  ? "Remove from the project (files stay on disk)"
                  : "Still used by the project; the engine says what if you try"
              }
              data-testid={`stem-remove-${stem.id}`}
            >
              Remove {stem.name}
            </button>
          </li>
        ))}
      </ul>
    </>
  );
}

function usedBy(stem: Stem): string {
  const u = stem.usage;
  const parts: string[] = [];
  if (u.clips.length > 0) parts.push(`${String(u.clips.length)} clip(s)`);
  if (u.samples.length > 0) parts.push(`${String(u.samples.length)} sample(s)`);
  if (u.derived.length > 0) parts.push(`${String(u.derived.length)} derived stem(s)`);
  if (u.corrections) parts.push("analysis corrections");
  return parts.join(", ");
}

function describe(error: unknown, fallback: string): string {
  return redactPaths(error instanceof Error && error.message ? error.message : fallback);
}
