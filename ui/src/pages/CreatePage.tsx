import { useCallback, useEffect, useState } from "react";

import type { EngineClient, GenerationJob, ProjectView } from "../api/client";
import { capability } from "../generation/capability";
import { fidelityEffect, useFidelity } from "../generation/fidelity";
import { TakeList } from "../generation/TakeList";
import { usePolling } from "../usePolling";
import { loadReference, storeReference, type Reference, type StudioPage } from "./pages";

interface Props {
  client: EngineClient;
  project: ProjectView | undefined;
  onNavigate: (page: StudioPage) => void;
  onChanged: () => void;
}

interface Brief {
  description: string;
  genre: string;
  mood: string;
  tempo: string;
  key: string;
  seconds: string;
  instruments: string[];
  vocals: "none" | "lead" | "lead and backing";
  lyrics: string;
}

const EMPTY: Brief = {
  description: "",
  genre: "",
  mood: "",
  tempo: "",
  key: "",
  seconds: "30",
  instruments: [],
  vocals: "none",
  lyrics: "",
};
const BRIEF_KEY = "xsample.create.brief";
const INSTRUMENTS = ["Drums", "Bass", "Guitar", "Piano", "Synth", "Strings", "Brass", "Percussion"];
const ACTIVE = new Set(["queued", "running", "cancelling"]);

/** The six things Create is about, in the order the page has always listed them. */
const ROWS: readonly { name: string; ids: readonly string[] }[] = [
  { name: "Generate music from a description", ids: ["music"] },
  { name: "Generate or add instruments", ids: ["instrument"] },
  { name: "Generate vocals and lyrics", ids: ["vocals", "lyrics"] },
  { name: "Transform genre", ids: ["transform"] },
  { name: "Follow a reference recording", ids: ["reference"] },
  { name: "Separate stems for editing", ids: ["separation"] },
];

function loadBrief(): Brief {
  try {
    const raw = window.localStorage.getItem(BRIEF_KEY);
    if (raw) return { ...EMPTY, ...(JSON.parse(raw) as Partial<Brief>) };
  } catch {
    // Start from an empty brief.
  }
  return EMPTY;
}

/** The text the model is given: the description plus the brief's other fields, in words. */
function briefPrompt(brief: Brief): string {
  const parts = [brief.description.trim(), brief.genre.trim(), brief.mood.trim()];
  if (brief.instruments.length > 0) parts.push(brief.instruments.join(", ").toLowerCase());
  if (brief.tempo.trim()) parts.push(`${brief.tempo.trim()} bpm`);
  if (brief.key.trim()) parts.push(`in ${brief.key.trim()}`);
  if (brief.vocals === "lead") parts.push("lead vocal");
  if (brief.vocals === "lead and backing") parts.push("lead vocal with backing vocal harmonies");
  return parts.filter(Boolean).join(", ");
}

/**
 * Create makes new music from a brief with the installed generation model. The result is a
 * take in the open project (one is made if none is open): listen first, then add it to the
 * Editor. When no model is installed the page says so and generates nothing.
 */
export function CreatePage({ client, project, onNavigate, onChanged }: Props) {
  const [brief, setBrief] = useState<Brief>(loadBrief);
  const [reference, setReference] = useState<Reference | undefined>(loadReference);
  const [fidelity, setFidelity] = useFidelity();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [note, setNote] = useState<string>();
  const [lyricsJob, setLyricsJob] = useState<GenerationJob>();
  const loadCaps = useCallback(() => client.generationCapabilities(), [client]);
  const caps = usePolling(loadCaps, 20000).data;
  const hasProject = project !== undefined;
  const loadGenerations = useCallback(
    () => (hasProject ? client.generations() : Promise.resolve(undefined)),
    [client, hasProject],
  );
  const [interval, setIntervalMs] = useState(3000);
  const generations = usePolling(loadGenerations, interval);
  const anyActive = (generations.data?.jobs ?? []).some((j) => ACTIVE.has(j.state));
  useEffect(() => {
    setIntervalMs(anyActive ? 700 : 3000);
  }, [anyActive]);

  useEffect(() => {
    try {
      window.localStorage.setItem(BRIEF_KEY, JSON.stringify(brief));
    } catch {
      // The brief then lasts only as long as the page.
    }
  }, [brief]);

  useEffect(() => {
    if (!lyricsJob || !ACTIVE.has(lyricsJob.state)) return;
    const timer = window.setTimeout(() => {
      client
        .generationJob(lyricsJob.id)
        .then((job) => {
          setLyricsJob(job);
          const text = (job.lyrics as { lyrics?: string } | null | undefined)?.lyrics;
          if (job.state === "succeeded" && text) setBrief((b) => ({ ...b, lyrics: text }));
        })
        .catch(() => {
          setLyricsJob(undefined);
        });
    }, 700);
    return () => {
      window.clearTimeout(timer);
    };
  }, [lyricsJob, client]);

  const set = <K extends keyof Brief>(key: K, value: Brief[K]) => {
    setBrief((b) => ({ ...b, [key]: value }));
  };

  const music = capability(caps, "music");
  const lyricsCap = capability(caps, "lyrics");
  const available = music?.available === true;
  const prompt = briefPrompt(brief);
  const seconds = Math.max(5, Math.min(480, Number(brief.seconds) || 30));
  const usableReference =
    reference && project?.id === reference.projectId ? reference.sourceId : undefined;
  const needsLyrics = brief.vocals !== "none" && !brief.lyrics.trim();
  const fail = (err: unknown) => {
    setError(err instanceof Error ? err.message : String(err));
  };

  const generate = () => {
    setBusy(true);
    setError(undefined);
    setNote(undefined);
    const ensureProject = project
      ? Promise.resolve(project)
      : client.createProject(
          `Create ${new Date().toISOString().slice(0, 16).replace("T", " ").replace(":", ".")}`,
          48000,
        );
    ensureProject
      .then(() => {
        onChanged();
        return client.startGeneration({
          task: "music",
          engine: "acestep",
          prompt,
          lyrics: brief.vocals === "none" ? "" : brief.lyrics,
          vocal_language: "en",
          vocal_kind: "lead",
          duration_s: seconds,
          fidelity: fidelity / 100,
          backend: "auto",
          reference_source_id: usableReference ?? null,
        });
      })
      .then((job) => {
        setNote(
          `Generating ${String(seconds)} s` +
            (job.estimate_s !== null ? `, about ${String(Math.round(job.estimate_s))} s` : "") +
            ". It appears under Takes when it is done.",
        );
        generations.refresh();
      })
      .catch(fail)
      .finally(() => {
        setBusy(false);
      });
  };

  return (
    <div className="workspace page-create" data-testid="create-page">
      <section className="panel full page-head">
        <div>
          <h2>Create</h2>
          <p className="muted small">
            Describe the music you want. It is generated on this computer
            {music?.engines.length ? " by ACE-Step 1.5" : ""}; the brief is not sent anywhere.
          </p>
        </div>
        {/* Until the engine has answered, neither "ready" nor "unavailable" is known. */}
        <span
          className={`badge ${available ? "ok" : caps ? "warn" : "info"}`}
          data-testid="create-status"
        >
          {available ? "Generation ready" : caps ? "Generation unavailable" : "Checking…"}
        </span>
      </section>

      <section className="panel" aria-labelledby="brief-title">
        <h2 id="brief-title">Brief</h2>
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault();
          }}
        >
          <label>
            Description
            <textarea
              rows={4}
              maxLength={1500}
              value={brief.description}
              placeholder="A slow, warm instrumental with brushed drums and upright bass"
              onChange={(e) => {
                set("description", e.target.value);
              }}
              data-testid="create-description"
            />
          </label>
          <div className="field-pair">
            <label>
              Genre
              <input
                value={brief.genre}
                maxLength={80}
                onChange={(e) => {
                  set("genre", e.target.value);
                }}
              />
            </label>
            <label>
              Mood
              <input
                value={brief.mood}
                maxLength={80}
                onChange={(e) => {
                  set("mood", e.target.value);
                }}
              />
            </label>
          </div>
          <div className="field-pair">
            <label>
              Tempo (BPM)
              <input
                type="number"
                min={30}
                max={300}
                value={brief.tempo}
                onChange={(e) => {
                  set("tempo", e.target.value);
                }}
              />
            </label>
            <label>
              Key
              <input
                value={brief.key}
                maxLength={20}
                placeholder="A minor"
                onChange={(e) => {
                  set("key", e.target.value);
                }}
              />
            </label>
            <label>
              Length (seconds)
              <input
                type="number"
                min={5}
                max={480}
                value={brief.seconds}
                onChange={(e) => {
                  set("seconds", e.target.value);
                }}
                data-testid="create-seconds"
              />
            </label>
          </div>
          <fieldset className="chips">
            <legend>Instruments</legend>
            {INSTRUMENTS.map((name) => (
              <label key={name} className="check">
                <input
                  type="checkbox"
                  checked={brief.instruments.includes(name)}
                  onChange={(e) => {
                    set(
                      "instruments",
                      e.target.checked
                        ? [...brief.instruments, name]
                        : brief.instruments.filter((i) => i !== name),
                    );
                  }}
                />
                {name}
              </label>
            ))}
          </fieldset>
          <label>
            Vocals
            <select
              value={brief.vocals}
              onChange={(e) => {
                set("vocals", e.target.value as Brief["vocals"]);
              }}
              data-testid="create-vocals"
            >
              <option value="none">None (instrumental)</option>
              <option value="lead">Lead vocal</option>
              <option value="lead and backing">Lead and backing vocals</option>
            </select>
          </label>
          {brief.vocals !== "none" && (
            <>
              <label>
                Lyrics
                <textarea
                  rows={6}
                  maxLength={4000}
                  value={brief.lyrics}
                  placeholder={"[Verse 1]\n…\n\n[Chorus]\n…"}
                  onChange={(e) => {
                    set("lyrics", e.target.value);
                  }}
                  data-testid="create-lyrics"
                />
              </label>
              <div className="row">
                <button
                  type="button"
                  className="secondary"
                  disabled={
                    !lyricsCap?.available ||
                    prompt.length < 3 ||
                    (lyricsJob !== undefined && ACTIVE.has(lyricsJob.state))
                  }
                  onClick={() => {
                    client.writeLyrics(prompt).then(setLyricsJob, fail);
                  }}
                  data-testid="create-write-lyrics"
                >
                  Write lyrics from the brief
                </button>
                {lyricsJob && ACTIVE.has(lyricsJob.state) && (
                  <span className="muted small">{lyricsJob.message ?? "Writing lyrics…"}</span>
                )}
              </div>
            </>
          )}
          {usableReference && (
            <>
              <label>
                Fidelity to the reference: <strong>{fidelity}%</strong>
                <input
                  type="range"
                  min={10}
                  max={100}
                  step={5}
                  value={fidelity}
                  onChange={(e) => {
                    setFidelity(Number(e.target.value));
                  }}
                  data-testid="create-fidelity"
                />
              </label>
              <p className="muted small">{fidelityEffect("music", "acestep", fidelity, true)}</p>
            </>
          )}
          <div className="row">
            <button
              type="button"
              disabled={!available || busy || prompt.length < 3 || needsLyrics}
              aria-describedby="generate-why"
              onClick={generate}
              data-testid="create-generate"
            >
              Generate
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setBrief(EMPTY);
              }}
              data-testid="create-clear"
            >
              Clear brief
            </button>
          </div>
          {available ? (
            <p id="generate-why" className="muted small" data-testid="create-why">
              {needsLyrics
                ? "Write or generate the lyrics to sing, or choose no vocals."
                : `Generates ${String(seconds)} s of stereo audio with ACE-Step 1.5 on ${
                    caps?.default_backend === "vulkan" ? "the GPU" : "the CPU"
                  }${usableReference ? ", following the reference recording" : ""}. ${
                    project ? "" : "A new project is made to hold it. "
                  }One generation is at most 8 minutes; longer pieces are not joined automatically.`}
            </p>
          ) : !caps ? (
            <p id="generate-why" className="muted small" data-testid="create-why">
              Asking the engine what is installed…
            </p>
          ) : (
            <p id="generate-why" className="notice warn small" data-testid="create-why">
              Generate is off: X-Sample has no generative model installed, and it does not call any
              online service. Nothing is generated or simulated here.
              {music?.reason ? ` (${music.reason}.)` : ""}
            </p>
          )}
          {note && (
            <p className="notice ok small" data-testid="create-note">
              {note}
            </p>
          )}
          {error && (
            <p className="notice bad small" role="alert" data-testid="create-error">
              {error}
            </p>
          )}
        </form>
      </section>

      <section className="panel" aria-labelledby="ref-title">
        <h2 id="ref-title">Reference</h2>
        {reference ? (
          <div className="stack" data-testid="create-reference">
            <p>
              <strong>{reference.name}</strong>
              <br />
              <span className="muted small">from project {reference.projectName}</span>
            </p>
            {project?.id !== reference.projectId ? (
              <p className="muted small">That project is not open right now.</p>
            ) : (
              <p className="muted small">
                The new music is generated from this recording’s audio, at the fidelity set in the
                brief.
              </p>
            )}
            <div className="row">
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  storeReference(undefined);
                  setReference(undefined);
                }}
              >
                Remove reference
              </button>
            </div>
          </div>
        ) : (
          <p className="muted">
            No reference chosen. On the Sample page, pick a recording and choose “Use as reference”.
          </p>
        )}
        <div className="row">
          <button
            type="button"
            className="secondary"
            onClick={() => {
              onNavigate("sample");
            }}
            data-testid="create-to-sample"
          >
            Go to Sample
          </button>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              onNavigate("editor");
            }}
          >
            Go to Editor
          </button>
        </div>

        <h3 className="spaced">What this computer can do</h3>
        <ul className="capabilities" data-testid="create-capabilities">
          {ROWS.map((row) => {
            const found = row.ids.map((id) => capability(caps, id));
            const ok = found.length > 0 && found.every((c) => c?.available === true);
            const first = found.find((c) => c && !c.available) ?? found[0];
            return (
              <li key={row.name}>
                <span>{row.name}</span>
                <span className={`badge ${ok ? "ok" : "warn"}`}>
                  {ok ? "available" : "unavailable"}
                </span>
                <span className="muted small full">
                  {ok ? first?.detail : (first?.reason ?? "No generative model is installed.")}
                </span>
              </li>
            );
          })}
        </ul>
        <p className="muted small">
          Instruments, vocals and genre changes work on a recording: use the AI studio in the
          Editor.
        </p>
      </section>

      {project && (
        <section className="panel full" aria-labelledby="create-takes-title">
          <h2 id="create-takes-title">Takes in “{project.name}”</h2>
          <TakeList
            client={client}
            project={project}
            generations={generations.data}
            tasks={["music"]}
            onChanged={() => {
              generations.refresh();
              onChanged();
            }}
            onError={setError}
            onAccepted={() => {
              setNote("Added to the Editor on its own track.");
            }}
          />
        </section>
      )}
    </div>
  );
}
