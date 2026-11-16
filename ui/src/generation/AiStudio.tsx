import { useCallback, useEffect, useMemo, useState } from "react";

import type {
  EngineClient,
  GenerationJob,
  GenerationRequest,
  ProjectView,
  Take,
} from "../api/client";
import { usePolling } from "../usePolling";
import { capability } from "./capability";
import { fidelityEffect, useFidelity } from "./fidelity";
import { TakeList } from "./TakeList";

interface Props {
  client: EngineClient;
  project: ProjectView;
  preferredSourceId: string | undefined;
  onChanged: () => void;
  onError: (message: string) => void;
}

type Tab = "instrument" | "vocals" | "transform";
const ACTIVE = new Set(["queued", "running", "cancelling"]);
const TABS: readonly { id: Tab; label: string }[] = [
  { id: "instrument", label: "Instrument" },
  { id: "vocals", label: "Vocals and lyrics" },
  { id: "transform", label: "Transform genre" },
];

/**
 * The Editor's AI panel: add an instrument, sing lyrics or transform the style of a recording.
 * Every result is a take that is listened to first and becomes an ordinary clip on its own
 * track when accepted. What a model cannot do is said, never simulated.
 */
export function AiStudio({ client, project, preferredSourceId, onChanged, onError }: Props) {
  const loadCaps = useCallback(() => client.generationCapabilities(), [client]);
  const caps = usePolling(loadCaps, 20000).data;
  const [interval, setIntervalMs] = useState(3000);
  const loadGenerations = useCallback(() => client.generations(), [client]);
  const generations = usePolling(loadGenerations, interval);
  const [fidelity, setFidelity] = useFidelity();
  const [tab, setTab] = useState<Tab>("instrument");
  const originals = useMemo(
    () => project.sources.filter((s) => s.media && s.status === "ok"),
    [project.sources],
  );
  const [sourceId, setSourceId] = useState<string>();
  const source =
    originals.find((s) => s.id === sourceId) ??
    originals.find((s) => s.id === preferredSourceId && s.origin !== "generated") ??
    originals.find((s) => s.origin !== "generated") ??
    originals[0];
  const [instrument, setInstrument] = useState("piano");
  const [engine, setEngine] = useState<"acestep" | "arranger">("acestep");
  const [instrumentPrompt, setInstrumentPrompt] = useState("");
  const [vocalKind, setVocalKind] = useState<"lead" | "backing">("lead");
  const [vocalPrompt, setVocalPrompt] = useState("");
  const [style, setStyle] = useState("");
  const [lyrics, setLyrics] = useState(project.lyrics);
  const [lyricsPrompt, setLyricsPrompt] = useState("");
  const [lyricsJob, setLyricsJob] = useState<GenerationJob>();
  const [ask, setAsk] = useState("");
  const [answer, setAnswer] = useState<{ text: string; request?: GenerationRequest }>();
  const [starting, setStarting] = useState(false);
  const [note, setNote] = useState<string>();

  const anyActive = (generations.data?.jobs ?? []).some((j) => ACTIVE.has(j.state));
  useEffect(() => {
    setIntervalMs(anyActive || lyricsJob ? 700 : 3000);
  }, [anyActive, lyricsJob]);
  // Follow the lyrics job; its text goes into the editor box and is saved with the project.
  useEffect(() => {
    if (!lyricsJob || !ACTIVE.has(lyricsJob.state)) return;
    const timer = window.setTimeout(() => {
      client
        .generationJob(lyricsJob.id)
        .then((job) => {
          setLyricsJob(job);
          const text = (job.lyrics as { lyrics?: string } | null | undefined)?.lyrics;
          if (job.state === "succeeded" && text) {
            setLyrics(text);
            void client.saveLyrics(text).then(onChanged, () => undefined);
          }
        })
        .catch(() => {
          setLyricsJob(undefined);
        });
    }, 700);
    return () => {
      window.clearTimeout(timer);
    };
  }, [lyricsJob, client, onChanged]);

  const instrumentCap = capability(caps, "instrument");
  const vocalsCap = capability(caps, "vocals");
  const lyricsCap = capability(caps, "lyrics");
  const transformCap = capability(caps, "transform");
  const engines = instrumentCap?.engines ?? [];
  const usedEngine = engines.includes(engine)
    ? engine
    : ((engines[0] as typeof engine | undefined) ?? engine);

  const start = (request: GenerationRequest) => {
    setStarting(true);
    setNote(undefined);
    client
      .startGeneration(request)
      .then((job) => {
        setNote(
          `Started: ${job.title}` +
            (job.estimate_s !== null ? ` (about ${String(Math.round(job.estimate_s))} s)` : ""),
        );
        generations.refresh();
      })
      .catch((err: unknown) => {
        onError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        setStarting(false);
      });
  };

  const base = (task: GenerationRequest["task"]): GenerationRequest => ({
    task,
    prompt: "",
    lyrics: "",
    vocal_language: "en",
    vocal_kind: "lead",
    duration_s: 30,
    fidelity: fidelity / 100,
    backend: "auto",
    source_id: source?.id ?? null,
  });

  const regenerate = (take: Take) => {
    // A composition is made again from Create, where its brief is.
    if (take.engine === "composer" || take.task === "composition_revision") return;
    start({
      ...base(take.task),
      engine: take.engine,
      prompt:
        take.task === "instrument" && take.engine === "acestep" ? instrumentPrompt : take.prompt,
      lyrics: take.lyrics,
      instrument: take.instrument,
      vocal_kind: take.vocal_kind ?? "lead",
      source_id: take.source_id,
      reference_source_id: take.reference_source_id,
      duration_s: Math.max(5, Math.min(480, Math.round(take.measurements.duration_s))),
      fidelity: fidelity / 100,
    });
  };

  const askAi = () => {
    const text = ask.trim();
    if (!text) return;
    setAnswer(undefined);
    client
      .generationIntent(text)
      .then((intent) => {
        if (intent.fidelity != null) setFidelity(intent.fidelity * 100);
        const f = intent.fidelity ?? fidelity / 100;
        if (intent.kind === "fidelity") {
          setAnswer({ text: `Fidelity is now ${String(Math.round(f * 100))}%.` });
        } else if (intent.kind === "lyrics") {
          setTab("vocals");
          setLyricsPrompt(intent.lyrics_prompt ?? text);
          setAnswer({ text: `${intent.summary}. Press “Write lyrics” below to start.` });
        } else if (intent.kind === "generation" && intent.request) {
          const r = intent.request as Partial<GenerationRequest>;
          if (intent.needs_source && !source) {
            setAnswer({ text: "Import or record audio first: this works on a recording." });
            return;
          }
          if (intent.needs_lyrics && !lyrics.trim()) {
            setTab("vocals");
            setAnswer({ text: "There are no lyrics yet. Write or generate them below first." });
            return;
          }
          const request: GenerationRequest = {
            ...base(r.task ?? "instrument"),
            ...r,
            fidelity: f,
            lyrics: r.task === "vocals" ? lyrics : "",
          };
          setAnswer({
            text: `${intent.summary}, at fidelity ${String(Math.round(f * 100))}%.`,
            request,
          });
        } else {
          setAnswer({
            text:
              intent.reason && intent.reason !== "not a generation request"
                ? intent.reason
                : "That is not something the generation models do. For mixing and editing commands (mute, gain, split, move) use the command box below.",
          });
        }
      })
      .catch((err: unknown) => {
        onError(err instanceof Error ? err.message : String(err));
      });
  };

  const sourceSeconds = source?.media ? source.media.frames / source.media.sample_rate : 0;
  const noSource = !source;
  const effect = fidelityEffect(
    tab === "vocals" ? "vocals" : tab,
    tab === "instrument" ? usedEngine : "acestep",
    fidelity,
  );

  return (
    <section className="panel full ai-studio" aria-labelledby="ai-title" data-testid="ai-studio">
      <div className="page-head">
        <div>
          <h2 id="ai-title">AI studio</h2>
          <p className="muted small">
            Runs on this computer (
            {caps?.default_backend === "vulkan" ? "GPU through Vulkan" : "CPU"}
            ). Nothing is uploaded.{" "}
            {caps?.engines
              .map((e) => `${e.name}: ${e.available ? "ready" : (e.reason ?? "unavailable")}`)
              .join(" · ")}
          </p>
        </div>
      </div>

      <form
        className="row ask"
        onSubmit={(e) => {
          e.preventDefault();
          askAi();
        }}
      >
        <input
          value={ask}
          maxLength={2000}
          placeholder="Ask in your own words: add a violin melody · turn this into R&B · add background harmonies"
          aria-label="Ask the AI studio"
          onChange={(e) => {
            setAsk(e.target.value);
          }}
          data-testid="ai-ask"
        />
        <button type="submit" disabled={!ask.trim()} data-testid="ai-ask-go">
          Understand
        </button>
      </form>
      {answer && (
        <div className="notice info small" data-testid="ai-answer">
          <p>{answer.text}</p>
          {answer.request && (
            <div className="row">
              <button
                type="button"
                disabled={starting}
                onClick={() => {
                  if (answer.request) start(answer.request);
                  setAnswer(undefined);
                  setAsk("");
                }}
                data-testid="ai-answer-run"
              >
                Start
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  setAnswer(undefined);
                }}
              >
                Dismiss
              </button>
            </div>
          )}
          <p className="muted">
            Requests are read by a fixed parser, not a language model; nothing starts until you
            press Start.
          </p>
        </div>
      )}

      <div className="ai-grid">
        <div className="stack">
          <div className="field-pair">
            <label>
              Recording to work on
              <select
                value={source?.id ?? ""}
                disabled={noSource}
                onChange={(e) => {
                  setSourceId(e.target.value);
                }}
                data-testid="ai-source"
              >
                {noSource && <option value="">No audio in this project</option>}
                {originals.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.original_name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Fidelity: <strong data-testid="ai-fidelity-value">{fidelity}%</strong>
              <input
                type="range"
                min={10}
                max={100}
                step={5}
                value={fidelity}
                onChange={(e) => {
                  setFidelity(Number(e.target.value));
                }}
                data-testid="ai-fidelity"
              />
            </label>
          </div>
          <p className="muted small" data-testid="ai-fidelity-effect">
            {effect}
          </p>

          <div className="tabs sub" role="tablist">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={tab === t.id}
                className={tab === t.id ? "tab active" : "tab"}
                onClick={() => {
                  setTab(t.id);
                }}
                data-testid={`ai-tab-${t.id}`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {tab === "instrument" && (
            <div className="stack" data-testid="ai-instrument">
              <div className="field-pair">
                <label>
                  Instrument
                  <select
                    value={instrument}
                    onChange={(e) => {
                      setInstrument(e.target.value);
                    }}
                    data-testid="ai-instrument-select"
                  >
                    {(caps?.instruments ?? []).map((i) => (
                      <option key={i.id} value={i.id}>
                        {i.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Made by
                  <select
                    value={usedEngine}
                    onChange={(e) => {
                      setEngine(e.target.value as typeof engine);
                    }}
                    data-testid="ai-engine"
                  >
                    <option value="acestep" disabled={!engines.includes("acestep")}>
                      ACE-Step (generative model, listens to the recording)
                    </option>
                    <option value="arranger" disabled={!engines.includes("arranger")}>
                      Arranger (notes from the analysis, played by a SoundFont)
                    </option>
                  </select>
                </label>
              </div>
              {usedEngine === "acestep" ? (
                <label>
                  Describe the part (optional)
                  <input
                    value={instrumentPrompt}
                    maxLength={300}
                    placeholder="soft, melodic, following the harmony"
                    onChange={(e) => {
                      setInstrumentPrompt(e.target.value);
                    }}
                  />
                </label>
              ) : (
                <p className="muted small">
                  The arranger follows the analysed beats, chords and key of the recording. Analyze
                  the recording first; correct the key or chords there if they are wrong.
                </p>
              )}
              <div className="row">
                <button
                  type="button"
                  disabled={noSource || starting || !instrumentCap?.available}
                  onClick={() => {
                    start({
                      ...base("instrument"),
                      engine: usedEngine,
                      instrument,
                      prompt: usedEngine === "acestep" ? instrumentPrompt : "",
                    });
                  }}
                  data-testid="ai-add-instrument"
                >
                  Add {instrument}
                </button>
                {sourceSeconds > 0 && instrumentCap?.available && (
                  <span className="muted small">
                    Writes {sourceSeconds.toFixed(0)} s on its own track.
                  </span>
                )}
              </div>
              {instrumentCap && !instrumentCap.available && (
                <p className="notice warn small">{instrumentCap.reason}</p>
              )}
            </div>
          )}

          {tab === "vocals" && (
            <div className="stack" data-testid="ai-vocals">
              <label>
                Lyrics (saved with the project)
                <textarea
                  rows={8}
                  maxLength={6000}
                  value={lyrics}
                  placeholder={"[Verse 1]\n…\n\n[Chorus]\n…"}
                  onChange={(e) => {
                    setLyrics(e.target.value);
                  }}
                  onBlur={() => {
                    if (lyrics !== project.lyrics) {
                      void client.saveLyrics(lyrics).then(onChanged, (err: unknown) => {
                        onError(err instanceof Error ? err.message : String(err));
                      });
                    }
                  }}
                  data-testid="ai-lyrics"
                />
              </label>
              <p className="muted small">
                Section tags such as [Verse 1] and [Chorus] shape the song. Keep lines to about 6–10
                syllables and rhyme line ends in pairs; a minute of music holds roughly 12–16 lines.
              </p>
              <div className="row wrap">
                <input
                  value={lyricsPrompt}
                  maxLength={500}
                  placeholder="romantic lyrics with natural rhymes, R&B, hopeful"
                  aria-label="What the lyrics are about"
                  onChange={(e) => {
                    setLyricsPrompt(e.target.value);
                  }}
                  data-testid="ai-lyrics-prompt"
                />
                <button
                  type="button"
                  className="secondary"
                  disabled={
                    !lyricsCap?.available ||
                    lyricsPrompt.trim().length < 3 ||
                    (lyricsJob !== undefined && ACTIVE.has(lyricsJob.state))
                  }
                  onClick={() => {
                    client.writeLyrics(lyricsPrompt.trim()).then(setLyricsJob, (err: unknown) => {
                      onError(err instanceof Error ? err.message : String(err));
                    });
                  }}
                  data-testid="ai-write-lyrics"
                >
                  Write lyrics
                </button>
              </div>
              {lyricsJob && ACTIVE.has(lyricsJob.state) && (
                <p className="muted small" data-testid="ai-lyrics-status">
                  {lyricsJob.message ?? "Writing lyrics…"}
                </p>
              )}
              {lyricsJob?.state === "failed" && (
                <p className="notice bad small">{lyricsJob.error}</p>
              )}
              <div className="field-pair">
                <label>
                  Voice
                  <select
                    value={vocalKind}
                    onChange={(e) => {
                      setVocalKind(e.target.value as typeof vocalKind);
                    }}
                    data-testid="ai-vocal-kind"
                  >
                    <option value="lead">Lead vocal</option>
                    <option value="backing">Background vocals / harmonies</option>
                  </select>
                </label>
                <label>
                  Describe the voice
                  <input
                    value={vocalPrompt}
                    maxLength={300}
                    placeholder="female, tender, soulful"
                    onChange={(e) => {
                      setVocalPrompt(e.target.value);
                    }}
                  />
                </label>
              </div>
              <div className="row">
                <button
                  type="button"
                  disabled={noSource || starting || !vocalsCap?.available || !lyrics.trim()}
                  onClick={() => {
                    start({
                      ...base("vocals"),
                      engine: "acestep",
                      vocal_kind: vocalKind,
                      lyrics,
                      prompt: vocalPrompt,
                    });
                  }}
                  data-testid="ai-add-vocals"
                >
                  Sing these lyrics
                </button>
              </div>
              <p className="muted small">
                The voice is the model’s own. It cannot copy or keep a particular singer, and
                replacing a vocal inside the recording is not available (that needs stem
                separation). How closely the words are followed has not been measured.
              </p>
              {vocalsCap && !vocalsCap.available && (
                <p className="notice warn small">{vocalsCap.reason}</p>
              )}
            </div>
          )}

          {tab === "transform" && (
            <div className="stack" data-testid="ai-transform">
              <label>
                Genre or style to transform into
                <input
                  value={style}
                  maxLength={500}
                  placeholder="smooth R&B with electric piano and deep bass · cinematic orchestral · acoustic jazz trio"
                  onChange={(e) => {
                    setStyle(e.target.value);
                  }}
                  data-testid="ai-style"
                />
              </label>
              <div className="row">
                <button
                  type="button"
                  disabled={noSource || starting || !transformCap?.available || !style.trim()}
                  onClick={() => {
                    start({ ...base("transform"), engine: "acestep", prompt: style.trim() });
                  }}
                  data-testid="ai-transform-go"
                >
                  Transform
                </button>
              </div>
              <p className="muted small">
                The whole recording is generated again in the new style and arrives as a new track
                next to the original, which is never changed. Mute one to compare.
              </p>
              {transformCap && !transformCap.available && (
                <p className="notice warn small">{transformCap.reason}</p>
              )}
            </div>
          )}
          {note && (
            <p className="notice ok small" data-testid="ai-note">
              {note}
            </p>
          )}
        </div>

        <div>
          <h3>Takes</h3>
          <TakeList
            client={client}
            project={project}
            generations={generations.data}
            onChanged={() => {
              generations.refresh();
              onChanged();
            }}
            onError={onError}
            onRegenerate={regenerate}
          />
        </div>
      </div>
    </section>
  );
}
