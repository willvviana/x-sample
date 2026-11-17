import { useCallback, useEffect, useState } from "react";

import type {
  EngineClient,
  Job,
  ProjectView,
  ReferenceComparison,
  ReferenceSummary,
} from "../api/client";
import { usePlayback } from "./playback";

interface Props {
  client: EngineClient;
  project: ProjectView;
  jobs: Job[];
  onChanged: () => void;
  onError: (message: string) => void;
}

const AB_SECONDS = 30;

function fmt(value: number | null | undefined, unit: string): string {
  if (value === null || value === undefined) return "—";
  return `${value.toFixed(unit === "" ? 2 : 1)}${unit ? ` ${unit}` : ""}`;
}

/**
 * Reference comparison (ADR-0031). The engine measures a reference recording the owner names
 * by its path and compares production characteristics with the mix; this panel shows them,
 * offers the suggestions as ordinary (undoable) edits or exports, and plays A/B with the
 * reference at the mix's loudness. The reference is never imported, copied or uploaded.
 */
export function ReferencePanel({ client, project, jobs, onChanged, onError }: Props) {
  const [path, setPath] = useState("");
  const [jobId, setJobId] = useState<string>();
  const [list, setList] = useState<ReferenceSummary[]>([]);
  const [selected, setSelected] = useState<string>();
  const [doc, setDoc] = useState<ReferenceComparison>();
  const [from, setFrom] = useState(0);
  const playback = usePlayback();

  const reload = useCallback(async () => {
    const items = await client.listReferences();
    setList(items);
    return items;
  }, [client]);

  useEffect(() => {
    void reload()
      .then((items) => {
        setSelected((current) => current ?? items[0]?.id);
      })
      .catch(() => undefined);
  }, [reload, project.id]);

  useEffect(() => {
    if (!selected) {
      setDoc(undefined);
      return;
    }
    let live = true;
    client
      .getReference(selected)
      .then((d) => {
        if (live) setDoc(d);
      })
      .catch((err: unknown) => {
        onError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      live = false;
    };
  }, [client, selected, onError]);

  const job = jobs.find((j) => j.id === jobId);
  useEffect(() => {
    if (!job || (job.state !== "succeeded" && job.state !== "failed")) return;
    setJobId(undefined);
    if (job.state === "failed") {
      onError(job.error ?? "The comparison failed");
      return;
    }
    const result = job.result as { reference_id?: string } | null;
    void reload().then(() => {
      setSelected(result?.reference_id);
    });
  }, [job, reload, onError]);

  const run = (action: () => Promise<unknown>) => {
    void action().catch((err: unknown) => {
      onError(err instanceof Error ? err.message : String(err));
    });
  };
  const timelineEnd = Math.max(0, ...project.clips.map((c) => c.timeline_start + c.duration));
  const rate = project.sample_rate;
  const playMix = () => {
    run(async () => {
      const start = Math.min(Math.round(from * rate), Math.max(0, timelineEnd - 1));
      const end = Math.min(timelineEnd, start + AB_SECONDS * rate);
      await playback.play(await client.renderMix(start, end));
    });
  };
  const playReference = () => {
    if (!doc) return;
    run(async () => {
      await playback.play(await client.referenceAudio(doc.id, from, AB_SECONDS));
    });
  };
  const comparison = doc?.comparison;
  const balance = comparison?.vocal_balance;

  return (
    <section className="panel" aria-labelledby="reference-title" data-testid="reference-panel">
      <div className="panel-head">
        <h2 id="reference-title">Reference comparison</h2>
      </div>
      <p className="small muted">
        Compares loudness, dynamics, tone and stereo width with a finished recording on this
        computer. The reference is only read: it is not imported, copied into the song or sent
        anywhere, and its melody, words and voice are not used.
      </p>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          run(async () => {
            const started = await client.addReference(path);
            setJobId(started.id);
          });
        }}
      >
        <label className="grow">
          Reference file (full path)
          <input
            value={path}
            placeholder="C:\Music\reference.mp3"
            data-testid="reference-path"
            onChange={(e) => {
              setPath(e.target.value);
            }}
          />
        </label>
        <button type="submit" disabled={!path.trim() || jobId !== undefined}>
          {jobId ? "Measuring…" : "Compare"}
        </button>
      </form>
      {job && <p className="small muted">{job.message ?? "Measuring…"}</p>}
      {list.length > 0 && (
        <label>
          Reference
          <select
            value={selected ?? ""}
            data-testid="reference-select"
            onChange={(e) => {
              setSelected(e.target.value || undefined);
            }}
          >
            {list.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} ({fmt(r.integrated_lufs, "LUFS")}, {r.measured_at.slice(0, 16)})
              </option>
            ))}
          </select>
        </label>
      )}
      {doc && comparison && (
        <>
          <p className="small muted">
            Measured against the mix as it was at {doc.measured_at.slice(0, 16)}. Compare again
            after changing the mix.
          </p>
          <table className="small" data-testid="reference-table">
            <thead>
              <tr>
                <th />
                <th>Your mix</th>
                <th>{doc.name}</th>
              </tr>
            </thead>
            <tbody>
              {comparison.rows.map((r) => (
                <tr key={r.label}>
                  <th scope="row">{r.label}</th>
                  <td>{fmt(r.mix, r.unit)}</td>
                  <td>{fmt(r.reference, r.unit)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small" data-testid="reference-balance">
            {balance?.available
              ? `Lead vs band while singing: ${fmt(
                  balance.lead_minus_band_while_singing_lu?.median,
                  "LU",
                )} (median).`
              : `Lead vs band: ${balance?.reason ?? "not measured"}.`}{" "}
            Reference vocal level: not measurable without its vocal stem.
          </p>
          <h3>Suggestions</h3>
          {comparison.suggestions.length === 0 && <p className="small muted">None.</p>}
          <ul className="small" data-testid="reference-suggestions">
            {comparison.suggestions.map((s) => (
              <li key={s.id}>
                {s.text}{" "}
                {s.kind === "track_gain" && s.track_id && s.gain !== undefined && (
                  <button
                    type="button"
                    onClick={() => {
                      const { track_id: trackId, gain } = s;
                      if (trackId === undefined || gain === undefined) return;
                      run(async () => {
                        await client.patchTrack(trackId, { gain });
                        onChanged();
                      });
                    }}
                  >
                    Apply (undoable)
                  </button>
                )}
                {s.kind === "export_master" && s.master_lufs !== undefined && timelineEnd > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      const lufs = s.master_lufs;
                      run(() =>
                        client.exportAudio({
                          kind: "selection",
                          start: 0,
                          end: timelineEnd,
                          name: `mix mastered ${String(lufs)} LUFS (after)`,
                          format: "wav",
                          subtype: "PCM_24",
                          master_lufs: lufs,
                        }),
                      );
                    }}
                  >
                    Export mastered
                  </button>
                )}
              </li>
            ))}
          </ul>
          <div className="row">
            <label>
              From (s)
              <input
                type="number"
                min={0}
                step={1}
                value={from}
                onChange={(e) => {
                  setFrom(Math.max(0, Number(e.target.value) || 0));
                }}
              />
            </label>
            <button type="button" onClick={playMix} disabled={timelineEnd === 0}>
              A: play mix
            </button>
            <button type="button" onClick={playReference}>
              B: play reference (matched)
            </button>
            <button type="button" onClick={playback.stop} disabled={!playback.playing}>
              Stop
            </button>
            <button
              type="button"
              disabled={timelineEnd === 0}
              onClick={() => {
                run(() =>
                  client.exportAudio({
                    kind: "selection",
                    start: 0,
                    end: timelineEnd,
                    name: "mix before reference changes",
                    format: "wav",
                    subtype: "PCM_24",
                  }),
                );
              }}
            >
              Export mix as is (before)
            </button>
            <button
              type="button"
              onClick={() => {
                const id = doc.id;
                run(async () => {
                  await client.deleteReference(id);
                  setSelected(undefined);
                  await reload();
                });
              }}
            >
              Forget
            </button>
          </div>
          <p className="small muted">
            B plays {AB_SECONDS} s of the reference at the mix's loudness (
            {fmt(comparison.playback_gain_db, "dB")}). Only listening can judge:{" "}
            {comparison.needs_listening.join(", ")}.
          </p>
          {playback.error && <p className="small error">{playback.error}</p>}
        </>
      )}
    </section>
  );
}
