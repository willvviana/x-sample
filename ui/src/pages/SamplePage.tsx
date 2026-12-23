import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

import type { EngineClient, Job, ProjectView } from "../api/client";
import { ImportPanel } from "../workspace/ImportPanel";
import { usePlayback } from "../workspace/playback";
import { Recorder } from "../workspace/Recorder";
import { formatDuration, formatPosition } from "../workspace/time";
import { usePeaks } from "../workspace/usePeaks";
import { storeReference, type StudioPage } from "./pages";

type Source = ProjectView["sources"][number];

interface Props {
  client: EngineClient;
  project: ProjectView;
  jobs: Job[];
  /** The running and recent audio jobs, as the editor shows them. */
  activity: ReactNode;
  apply: (action: () => Promise<unknown>) => Promise<void>;
  error: string | undefined;
  onError: (message: string) => void;
  onDismiss: () => void;
  onNavigate: (page: StudioPage) => void;
}

/** The engine renders at most this much for one preview. */
const AUDITION_LIMIT_S = 120;
const ORIGIN: Record<Source["origin"], string> = {
  import: "Imported",
  recording: "Recorded",
  separation: "Stem",
  generated: "Generated",
};

/**
 * Bring audio in (file or recording), look at it and listen to it before it is edited. Each
 * source is played as it was imported: no track gain, no clips. Nothing here changes a file.
 */
export function SamplePage({
  client,
  project,
  jobs,
  activity,
  apply,
  error,
  onError,
  onDismiss,
  onNavigate,
}: Props) {
  const playback = usePlayback();
  const [playingId, setPlayingId] = useState<string>();
  const [loadingId, setLoadingId] = useState<string>();
  const [note, setNote] = useState<string>();
  const abort = useRef<AbortController>(undefined);

  useEffect(
    () => () => {
      abort.current?.abort();
    },
    [],
  );

  const stop = () => {
    abort.current?.abort();
    abort.current = undefined;
    setLoadingId(undefined);
    playback.stop();
  };

  const audition = (source: Source) => {
    const wasThis = (playback.playing && playingId === source.id) || loadingId === source.id;
    stop();
    if (wasThis || !source.media) return;
    const controller = new AbortController();
    abort.current = controller;
    setLoadingId(source.id);
    const end = Math.min(source.media.frames, AUDITION_LIMIT_S * source.media.sample_rate);
    client
      .renderSource(source.id, 0, end, controller.signal)
      .then((bytes) => {
        if (controller.signal.aborted) return;
        abort.current = undefined;
        setLoadingId(undefined);
        setPlayingId(source.id);
        return playback.play(bytes);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        abort.current = undefined;
        setLoadingId(undefined);
        onError(err instanceof Error ? err.message : String(err));
      });
  };

  const place = (source: Source) => {
    setNote(undefined);
    void apply(async () => {
      await client.placeSources([{ source_id: source.id }], project.length_samples);
      setNote(`“${source.original_name}” was added to the end of the timeline on a new track.`);
    });
  };

  return (
    <div className="workspace page-sample" data-testid="sample-page">
      <section className="panel full page-head">
        <div>
          <h2>Sample</h2>
          <p className="muted small">
            Project <strong data-testid="sample-project">{project.name}</strong> ·{" "}
            {project.sample_rate} Hz · {project.sources.length} source(s)
          </p>
        </div>
        <div className="row">
          <button
            type="button"
            onClick={() => {
              stop();
              onNavigate("editor");
            }}
            data-testid="sample-to-editor"
          >
            Open in Editor
          </button>
        </div>
      </section>

      {error && (
        <div className="notice bad full" role="alert" data-testid="workspace-error">
          {error}
          <button type="button" className="secondary" onClick={onDismiss}>
            Dismiss
          </button>
        </div>
      )}
      {note && (
        <p className="notice info full" role="status" data-testid="sample-note">
          {note}
        </p>
      )}
      {playback.error && <p className="notice bad full">Playback failed: {playback.error}</p>}

      <ImportPanel client={client} disabled={false} apply={apply} />
      <Recorder client={client} jobs={jobs} onError={onError} />

      <section className="panel full" aria-labelledby="sources-title">
        <h2 id="sources-title">Sources</h2>
        {project.sources.length === 0 ? (
          <p className="muted" data-testid="sample-empty">
            No audio yet. Import a file or record above.
          </p>
        ) : (
          <ul className="source-cards" data-testid="sample-sources">
            {project.sources.map((source) => {
              const playing = playback.playing && playingId === source.id;
              const loading = loadingId === source.id;
              const media = source.media;
              const long = media !== undefined && media !== null;
              const cut = long && media.frames > AUDITION_LIMIT_S * media.sample_rate;
              return (
                <li key={source.id} data-testid="sample-source" data-source-id={source.id}>
                  <div className="source-head">
                    <strong>{source.original_name}</strong>
                    <span className="badge info">{ORIGIN[source.origin]}</span>
                    <span className="muted small">
                      {source.codec} · {source.sample_rate} Hz · {source.channels} ch
                      {source.bit_rate
                        ? ` · ${String(Math.round(source.bit_rate / 1000))} kbit/s`
                        : ""}
                      {media ? ` · ${formatDuration(media.frames, media.sample_rate)}` : ""}
                      {media ? ` · peak ${media.peak.toFixed(2)}` : ""}
                    </span>
                  </div>
                  {media ? (
                    <SourceWave client={client} project={project} source={source} />
                  ) : (
                    <p className="muted small">
                      The working copy of this file must be rebuilt before it can be shown or played
                      (Editor page).
                    </p>
                  )}
                  <div className="row">
                    <button
                      type="button"
                      disabled={!media}
                      aria-pressed={playing}
                      onClick={() => {
                        audition(source);
                      }}
                      data-testid="sample-audition"
                    >
                      {playing ? "Stop" : loading ? "Preparing… (cancel)" : "Listen"}
                    </button>
                    {playing && playback.elapsed !== null && media && (
                      <span className="muted small" data-testid="sample-elapsed">
                        {formatPosition(
                          Math.round(playback.elapsed * media.sample_rate),
                          media.sample_rate,
                        )}
                      </span>
                    )}
                    <button
                      type="button"
                      className="secondary"
                      disabled={!media}
                      onClick={() => {
                        place(source);
                      }}
                      data-testid="sample-place"
                    >
                      Add to timeline
                    </button>
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => {
                        storeReference({
                          projectId: project.id,
                          projectName: project.name,
                          sourceId: source.id,
                          name: source.original_name,
                        });
                        stop();
                        onNavigate("create");
                      }}
                      data-testid="sample-reference"
                    >
                      Use as reference
                    </button>
                    {source.media && (
                      <Transcript key={source.id} client={client} source={source.id} />
                    )}
                    {cut && (
                      <span className="muted small">
                        Listening covers the first {AUDITION_LIMIT_S} seconds.
                      </span>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
      {activity}
    </div>
  );
}

const WAVE_HEIGHT = 64;

/** The whole source at a glance: one min/max column per pixel, from the engine's peak data. */
function SourceWave(props: { client: EngineClient; project: ProjectView; source: Source }) {
  const { client, project, source } = props;
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);

  useLayoutEffect(() => {
    const el = frame.current;
    if (!el) return;
    const measure = () => {
      setWidth(Math.max(0, Math.floor(el.clientWidth)));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => {
      observer.disconnect();
    };
  }, []);

  const frames = source.media?.frames ?? 0;
  const usable = source.status === "ok";
  const loaded = usePeaks({
    client,
    projectId: project.id,
    revision: project.revision,
    sourceId: source.id,
    start: 0,
    end: frames,
    columns: width,
    enabled: usable && frames > 0 && width > 0,
  });
  const peaks = loaded.peaks;

  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx) return;
    ctx.clearRect(0, 0, el.width, el.height);
    if (!peaks) return;
    ctx.fillStyle = getComputedStyle(el).getPropertyValue("--wave").trim() || "#8b7dff";
    const band = el.height / peaks.channels;
    for (let ch = 0; ch < peaks.channels; ch++) {
      const mins = peaks.min[ch] ?? [];
      const maxs = peaks.max[ch] ?? [];
      const mid = band * ch + band / 2;
      for (let x = 0; x < mins.length; x++) {
        const lo = ((mins[x] ?? 0) / peaks.scale) * (band / 2);
        const hi = ((maxs[x] ?? 0) / peaks.scale) * (band / 2);
        ctx.fillRect(x, mid - hi, 1, Math.max(1, hi - lo));
      }
    }
  }, [peaks, loaded.key]);

  return (
    <div
      className="source-wave"
      ref={frame}
      data-testid="sample-wave"
      data-drawn={peaks !== undefined}
    >
      <canvas ref={canvas} width={Math.max(1, width)} height={WAVE_HEIGHT} aria-hidden="true" />
      {loaded.failure && <span className="muted small">Waveform unavailable</span>}
    </div>
  );
}

function Transcript({ client, source }: { client: EngineClient; source: string }) {
  const [job, setJob] = useState<Job>();
  const [error, setError] = useState("");
  const [language, setLanguage] = useState<"en" | "pt">("en");
  const [sending, setSending] = useState(false);
  const active = job && !["succeeded", "failed", "cancelled"].includes(job.state);
  const fail = (e: unknown) => {
    setError(e instanceof Error ? e.message : String(e));
  };
  useEffect(() => {
    if (!job || !active) return;
    const timer = window.setTimeout(() => {
      client.jobStatus(job.id).then(setJob, fail);
    }, 1000);
    return () => {
      window.clearTimeout(timer);
    };
  }, [job, active, client]);
  const transcript = job?.result?.text;
  return (
    <details>
      <summary>Transcribe recording</summary>
      <p className="small muted">
        Offline Whisper · up to 10 minutes. Check the text before using it.
      </p>
      <select
        aria-label="Recording language"
        disabled={sending || Boolean(active)}
        value={language}
        onChange={(e) => {
          setLanguage(e.target.value === "pt" ? "pt" : "en");
        }}
      >
        <option value="en">English</option>
        <option value="pt">Português</option>
      </select>
      <button
        type="button"
        disabled={sending || Boolean(active)}
        onClick={() => {
          setError("");
          setSending(true);
          client
            .transcribe(source, language)
            .then(setJob, fail)
            .finally(() => {
              setSending(false);
            });
        }}
      >
        Transcribe locally
      </button>
      {active && (
        <button
          type="button"
          onClick={() => {
            client.cancelJob(job.id).then(setJob, fail);
          }}
        >
          Cancel transcription
        </button>
      )}
      {(error || job?.error) && <p role="alert">{error || job?.error}</p>}
      {typeof transcript === "string" && (
        <textarea
          aria-label="Estimated transcript"
          value={transcript || "No speech detected."}
          readOnly
        />
      )}
    </details>
  );
}
