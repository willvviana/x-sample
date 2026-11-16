import { useRef, useState } from "react";

import type { EngineClient, GenerationJob, Generations, ProjectView, Take } from "../api/client";
import { usePlayback } from "../workspace/playback";

interface Props {
  client: EngineClient;
  project: ProjectView;
  generations: Generations | undefined;
  /** Show only these tasks (Create shows music; the Editor shows everything). */
  tasks?: readonly Take["task"][];
  onChanged: () => void;
  onError: (message: string) => void;
  onRegenerate?: (take: Take) => void;
  onAccepted?: (take: Take) => void;
}

/** Wait until every instrument of an accepted composition is a track of the project. */
async function tracksArrived(client: EngineClient, take: Take): Promise<void> {
  const wanted = take.parts?.length ?? 1;
  for (let i = 0; i < 600; i += 1) {
    const view = await client.currentProject();
    const have = (view?.sources ?? []).filter(
      (s) => (s.generation as { id?: string } | null | undefined)?.id === take.id,
    ).length;
    if (have >= wanted) return;
    await new Promise((resolve) => window.setTimeout(resolve, 300));
  }
  throw new Error("The tracks were not added in time; look at the jobs on the System page.");
}

const REVISION_ACCEPT: Record<"regenerate" | "replace" | "add", string> = {
  regenerate: "Use this version (the old one stays for undo)",
  replace: "Replace the part with this instrument",
  add: "Add as a new track",
};

const ACTIVE = new Set(["queued", "running", "cancelling"]);

function formatClock(seconds: number): string {
  const whole = Math.round(seconds);
  return `${String(Math.floor(whole / 60))}:${String(whole % 60).padStart(2, "0")}`;
}

function db(value: number | null): string {
  return value === null ? "silent" : `${value.toFixed(1)} dBFS`;
}

function JobRow({
  job,
  client,
  onChanged,
}: {
  job: GenerationJob;
  client: EngineClient;
  onChanged: () => void;
}) {
  const active = ACTIVE.has(job.state);
  const elapsed = job.started_at ? Math.max(0, Date.now() / 1000 - job.started_at) : 0;
  return (
    <li className="take job" data-testid="generation-job" data-state={job.state}>
      <div className="take-head">
        <strong>{job.title || job.task}</strong>
        <span className={`badge ${job.state === "failed" ? "bad" : active ? "info" : "ok"}`}>
          {job.state}
        </span>
      </div>
      {active && (
        <>
          <div
            className="progress"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(job.progress * 100)}
          >
            <div className="bar" style={{ width: `${String(Math.round(job.progress * 100))}%` }} />
          </div>
          <p className="muted small">
            {job.message ?? "Waiting for the worker"} · {job.backend === "vulkan" ? "GPU" : "CPU"}
            {job.estimate_s !== null &&
              ` · about ${String(Math.round(job.estimate_s))} s expected, ${String(Math.round(elapsed))} s so far`}
          </p>
          <div className="row">
            <button
              type="button"
              className="secondary"
              disabled={job.state === "cancelling"}
              onClick={() => {
                void client.cancelGeneration(job.id).then(onChanged, onChanged);
              }}
              data-testid="generation-cancel"
            >
              Cancel
            </button>
          </div>
        </>
      )}
      {job.state === "failed" && <p className="notice bad small">{job.error ?? "Failed"}</p>}
    </li>
  );
}

/** Running generations and finished takes: listen, compare with the original, accept or discard. */
export function TakeList({
  client,
  project,
  generations,
  tasks,
  onChanged,
  onError,
  onRegenerate,
  onAccepted,
}: Props) {
  const playback = usePlayback();
  const [playing, setPlaying] = useState<string>();
  const [busy, setBusy] = useState<string>();
  const abort = useRef<AbortController | undefined>(undefined);

  const stop = () => {
    abort.current?.abort();
    abort.current = undefined;
    playback.stop();
    setPlaying(undefined);
  };

  const listen = (key: string, load: (signal: AbortSignal) => Promise<ArrayBuffer>) => {
    const same = playing === key;
    stop();
    if (same) return;
    const controller = new AbortController();
    abort.current = controller;
    setPlaying(key);
    load(controller.signal)
      .then((bytes) => (controller.signal.aborted ? undefined : playback.play(bytes)))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setPlaying(undefined);
        onError(err instanceof Error ? err.message : String(err));
      });
  };

  const jobs = (generations?.jobs ?? []).filter(
    (j) =>
      (j.kind === "generate_audio" || j.kind === "compose_music") &&
      (ACTIVE.has(j.state) || j.state === "failed") &&
      (!tasks || tasks.includes(j.task as Take["task"])),
  );
  const shownFailed = jobs.filter((j) => j.state === "failed").slice(0, 2);
  const takes = (generations?.takes ?? []).filter((t) => !tasks || tasks.includes(t.task));
  const isPlaying = (key: string) => playing === key && (playback.playing || playing === key);

  return (
    <div className="takes" data-testid="takes">
      <ul className="take-list">
        {jobs
          .filter((j) => ACTIVE.has(j.state))
          .concat(shownFailed)
          .map((job) => (
            <JobRow key={job.id} job={job} client={client} onChanged={onChanged} />
          ))}
        {takes.map((take) => {
          const source = project.sources.find((s) => s.id === take.source_id);
          const m = take.measurements;
          const sim = take.similarity_to_source;
          return (
            <li key={take.id} className="take" data-testid="take" data-task={take.task}>
              <div className="take-head">
                <strong data-testid="take-title">{take.title}</strong>
                <span className="badge info">{take.model.name}</span>
                {take.accepted_at && <span className="badge ok">in the Editor</span>}
              </div>
              <p className="muted small">
                {m.duration_s.toFixed(1)} s · {take.device === "vulkan" ? "GPU (Vulkan)" : "CPU"} ·
                made in {take.timings.wall_s.toFixed(0)} s
                {take.composition ? "" : ` · fidelity ${String(Math.round(take.fidelity * 100))}%`}{" "}
                · seed {take.seed}
                {source ? ` · over “${source.original_name}”` : ""}
              </p>
              {take.composition && take.parts && (
                <p className="small" data-testid="take-composition">
                  {take.composition.key}, {take.composition.bpm} bpm, {take.composition.bars} bars ·
                  separate tracks: {take.parts.map((part) => part.name).join(", ")}
                </p>
              )}
              {take.vocal_measurements && (
                <p className="small" data-testid="take-vocal">
                  Sung in:{" "}
                  {take.vocal_measurements.sections
                    .filter((s) => s.lines > 0)
                    .map(
                      (s) =>
                        `${s.section} (voice ${String(Math.round(s.voiced_fraction * 100))}% of the time)`,
                    )
                    .join(", ")}
                  {take.vocal_measurements.in_key_fraction !== undefined &&
                    ` · ${String(Math.round(take.vocal_measurements.in_key_fraction * 100))}% of the sung pitch in the key`}
                  {take.vocal_measurements.median_note &&
                    ` · around ${take.vocal_measurements.median_note}`}
                  . Whether every word is the lyric is not verified: listen.
                </p>
              )}
              <div className="row wrap">
                <button
                  type="button"
                  onClick={() => {
                    listen(take.id, (signal) => client.takeAudio(take.id, signal));
                  }}
                  data-testid="take-play"
                >
                  {isPlaying(take.id) ? "Stop" : "Listen"}
                </button>
                {source?.media && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      const media = source.media;
                      if (!media) return;
                      const end = Math.min(media.frames, 120 * media.sample_rate);
                      listen(`orig-${take.id}`, (signal) =>
                        client.renderSource(source.id, 0, end, signal),
                      );
                    }}
                    data-testid="take-original"
                  >
                    {isPlaying(`orig-${take.id}`) ? "Stop" : "Listen to the original"}
                  </button>
                )}
                <button
                  type="button"
                  disabled={busy === take.id}
                  onClick={() => {
                    stop();
                    setBusy(take.id);
                    client
                      .acceptTake(take.id)
                      .then(() => tracksArrived(client, take))
                      .then(() => {
                        onAccepted?.(take);
                        onChanged();
                      })
                      .catch((err: unknown) => {
                        onError(err instanceof Error ? err.message : String(err));
                      })
                      .finally(() => {
                        setBusy(undefined);
                      });
                  }}
                  data-testid="take-accept"
                >
                  {busy === take.id
                    ? "Adding…"
                    : take.accepted_at
                      ? "Add again"
                      : take.revision
                        ? REVISION_ACCEPT[take.revision.action]
                        : take.parts
                          ? `Add ${String(take.parts.length)} tracks to the Editor`
                          : "Add to the Editor"}
                </button>
                {onRegenerate && (
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      onRegenerate(take);
                    }}
                    data-testid="take-regenerate"
                  >
                    Regenerate
                  </button>
                )}
                <button
                  type="button"
                  className="secondary"
                  disabled={busy === take.id}
                  onClick={() => {
                    stop();
                    void client.discardTake(take.id).then(onChanged, (err: unknown) => {
                      onError(err instanceof Error ? err.message : String(err));
                    });
                  }}
                  data-testid="take-discard"
                >
                  Discard
                </button>
              </div>
              <details className="small">
                <summary>What made this and what was measured</summary>
                <p>
                  <strong>{take.model.name}</strong>: {take.model.kind}. License:{" "}
                  {take.model.license}.
                </p>
                {take.prompt && <p>Request: {take.prompt}</p>}
                {take.composition && (
                  <p data-testid="take-sections">
                    Sections:{" "}
                    {take.composition.sections
                      .map((sec) => `${sec.name} (${formatClock(sec.start_s)})`)
                      .join(", ")}
                    .
                    {typeof take.composition.loudness?.integrated_lufs === "number" &&
                      ` Loudness of the unmastered mix: ${take.composition.loudness.integrated_lufs.toFixed(1)} LUFS.`}
                  </p>
                )}
                {take.fidelity_mapping && <p>Fidelity: {take.fidelity_mapping}</p>}
                <p data-testid="take-measured">
                  Measured: peak {db(m.peak_dbfs)}, level {db(m.rms_dbfs)}, {m.clipped_samples}{" "}
                  clipped samples, {Math.round(m.silent_fraction * 100)}% silent seconds.
                  {sim &&
                    ` Compared with its source: loudness contour ${sim.loudness_contour.toFixed(2)}, harmony ${sim.harmony.toFixed(2)} (1 = same, 0 = unrelated).`}
                </p>
                {take.notes.map((note) => (
                  <p key={note} className="notice warn">
                    {note}
                  </p>
                ))}
                <p className="muted">
                  These are signal measurements. Nobody has listened to this take for you.
                </p>
              </details>
            </li>
          );
        })}
      </ul>
      {jobs.length === 0 && takes.length === 0 && (
        <p className="muted small" data-testid="takes-empty">
          Nothing generated yet. A finished generation appears here to listen to before it is added
          to the Editor.
        </p>
      )}
      {playback.error && <p className="notice bad small">{playback.error}</p>}
    </div>
  );
}
