import ecoa from "./ecoa.json";
import { useCallback, useEffect, useState } from "react";

import type {
  BriefReading,
  EngineClient,
  GenerationJob,
  ProjectView,
  SongwritingOptions,
} from "../api/client";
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

type EngineChoice = "auto" | "composer" | "acestep";

interface Brief {
  description: string;
  title: string;
  engine: EngineChoice;
  genre: string;
  subgenre: string;
  mood: string;
  tempo: string;
  key: string;
  seconds: string;
  instruments: string[];
  vocals: "none" | "lead" | "lead and backing";
  lyrics: string;
  /** Optional songwriting direction for the lyrics (engine: generation/songwriting.py). */
  direction: "none" | "worship";
  worshipStyle: string;
  passage: string;
  theme: string;
  vocalStyle: string;
  color: string;
  rhyme: "natural" | "AABB" | "ABAB" | "free";
  /** Structured Composition in song form: introduction, verse, chorus, ending. */
  songForm: boolean;
  /** Played by phrase (engine: generation/performance.py, ADR-0032) instead of the composer's
   * own seeded variation. */
  phrased: boolean;
  /** Piano rendered by the optional Salamander Grand Piano (ADR-0033) when installed. */
  sampledPiano: boolean;
  /** Song form arranged to leave room for a singer from the start (ADR-0034). */
  vocalFocus: boolean;
}

const EMPTY: Brief = {
  description: "",
  title: "",
  engine: "auto",
  genre: "",
  subgenre: "",
  mood: "",
  tempo: "",
  key: "",
  seconds: "30",
  instruments: [],
  vocals: "none",
  lyrics: "",
  direction: "none",
  worshipStyle: "worship",
  passage: "Psalm 23",
  theme: "",
  vocalStyle: "",
  color: "",
  rhyme: "natural",
  songForm: false,
  phrased: false,
  sampledPiano: false,
  vocalFocus: false,
};
const BRIEF_KEY = "xsample.create.brief";
/** `composer` is the instrument's name in Structured Composition; without one only ACE-Step. */
const INSTRUMENTS: readonly { label: string; composer?: string }[] = [
  { label: "Piano", composer: "piano" },
  { label: "Violin", composer: "violin" },
  { label: "Cello", composer: "cello" },
  { label: "Flute", composer: "flute" },
  { label: "Strings", composer: "strings" },
  { label: "Guitar", composer: "guitar" },
  { label: "Synth", composer: "synth" },
  { label: "Bass", composer: "bass" },
  { label: "Drums", composer: "drums" },
  { label: "Brass" },
  { label: "Percussion" },
];
const LENGTHS: readonly { label: string; seconds: number }[] = [
  { label: "30 s", seconds: 30 },
  { label: "1 min", seconds: 60 },
  { label: "2 min", seconds: 120 },
  { label: "3 min", seconds: 180 },
  { label: "5 min", seconds: 300 },
];
const ACTIVE = new Set(["queued", "running", "cancelling"]);

/** The things Create is about, in the order the page lists them. */
const ROWS: readonly { name: string; ids: readonly string[] }[] = [
  { name: "Compose a piece with separate instrument tracks", ids: ["composition"] },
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

/** The text the engine is given: the description plus the brief's other fields, in words. */
function briefPrompt(brief: Brief): string {
  const parts = [
    brief.description.trim(),
    brief.genre.trim(),
    brief.subgenre.trim(),
    brief.mood.trim(),
  ];
  if (brief.instruments.length > 0) parts.push(brief.instruments.join(", ").toLowerCase());
  if (brief.engine !== "composer" && brief.color.trim()) parts.push(brief.color.trim());
  if (brief.vocals !== "none" && brief.direction === "none" && brief.vocalStyle.trim())
    parts.push(brief.vocalStyle.trim());
  if (brief.tempo.trim()) parts.push(`${brief.tempo.trim()} bpm`);
  if (brief.key.trim()) parts.push(`in ${brief.key.trim()}`);
  if (brief.vocals === "lead") parts.push("lead vocal");
  if (brief.vocals === "lead and backing") parts.push("lead vocal with backing vocal harmonies");
  if (brief.direction === "worship") parts.push("Christian worship");
  return parts.filter(Boolean).join(", ");
}

/**
 * Create makes new music from a brief. Structured Composition writes the notes and renders
 * every instrument as its own track; AI Audio Generation (ACE-Step) writes one stereo
 * recording. The result is a take in the open project (one is made if none is open): listen
 * first, then add it to the Editor. What is not installed is said, and nothing is simulated.
 */
export function CreatePage({ client, project, onNavigate, onChanged }: Props) {
  const [brief, setBrief] = useState<Brief>(loadBrief);
  const [reference, setReference] = useState<Reference | undefined>(loadReference);
  const [fidelity, setFidelity] = useFidelity();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [note, setNote] = useState<string>();
  const [lyricsJob, setLyricsJob] = useState<GenerationJob>();
  const [lyricsNote, setLyricsNote] = useState<string>();
  const [songwriting, setSongwriting] = useState<SongwritingOptions>();
  const [reading, setReading] = useState<BriefReading>();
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
          const result = job.lyrics as
            { lyrics?: string; provenance?: { note?: string } } | null | undefined;
          const text = result?.lyrics;
          if (job.state === "succeeded" && text) {
            setBrief((b) => ({ ...b, lyrics: text }));
            setLyricsNote(result.provenance?.note);
          }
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

  const prompt = briefPrompt(brief);
  // What the engine's reader takes from the brief, shown before anything is generated.
  useEffect(() => {
    if (prompt.length < 3) {
      setReading(undefined);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      client.readBrief(prompt, controller.signal).then(setReading, () => {
        // The reading is a convenience; Generate reports real errors.
      });
    }, 400);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [client, prompt]);

  const music = capability(caps, "music");
  const composition = capability(caps, "composition");
  const lyricsCap = capability(caps, "lyrics");
  const canCompose = composition?.available === true;
  const salamander = caps?.engines.find((e) => e.id === "salamander");
  const canGenerate = music?.available === true;
  const usableReference =
    reference && project?.id === reference.projectId ? reference.sourceId : undefined;
  const wantsVocals = brief.vocals !== "none";
  // Automatic: the engine that can do what the brief asks; separate tracks when both can.
  let engine: "composer" | "acestep";
  let why: string;
  if (brief.engine !== "auto") {
    engine = brief.engine;
    why = "chosen in the brief";
  } else if (wantsVocals || usableReference) {
    engine = "acestep";
    why = wantsVocals
      ? "the brief asks for vocals, which Structured Composition cannot write"
      : "a reference recording is followed by the audio model";
  } else if (reading?.recommended_engine === "acestep") {
    engine = "acestep";
    why = reading.recommended_because;
  } else if (!canCompose && canGenerate) {
    engine = "acestep";
    why = "Structured Composition is not installed";
  } else {
    engine = "composer";
    why = "every instrument gets its own editable track";
  }
  const composer = engine === "composer";
  const available = composer ? canCompose : canGenerate;
  const anyAvailable = canCompose || canGenerate;
  const limit = composer ? 600 : 480;
  const seconds = Math.max(composer ? 10 : 5, Math.min(limit, Number(brief.seconds) || 30));
  const [windowInfo, setWindowInfo] = useState<Awaited<ReturnType<EngineClient["songWindow"]>>>();
  const [solo, setSolo] = useState(false);
  const separate = solo && brief.vocals === "lead" && !!usableReference && !composer;
  const guideSeconds = separate ? 480 : seconds;
  const [protect, setProtect] = useState(true);
  useEffect(() => {
    setWindowInfo(undefined);
    if (!usableReference || !wantsVocals || composer) return;
    let stale = false;
    void client.songWindow(usableReference, guideSeconds).then(
      (info) => {
        if (!stale) setWindowInfo(info);
      },
      () => {
        if (!stale) setWindowInfo(null);
      },
    );
    return () => {
      stale = true;
    };
  }, [client, usableReference, guideSeconds, wantsVocals, composer, project?.revision]);
  const needsLyrics = !composer && wantsVocals && !brief.lyrics.trim();
  const chosen = INSTRUMENTS.filter((i) => brief.instruments.includes(i.label));
  const notComposable = chosen.filter((i) => !i.composer).map((i) => i.label);
  const blocked = composer && (wantsVocals || usableReference !== undefined);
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
          brief.title.trim() ||
            `Create ${new Date().toISOString().slice(0, 16).replace("T", " ").replace(":", ".")}`,
          48000,
        );
    ensureProject
      .then(() => {
        onChanged();
        if (composer) {
          const ids = chosen.flatMap((i) => (i.composer ? [i.composer] : []));
          const tempo = Number(brief.tempo);
          return client.startComposition({
            description: prompt,
            title: brief.title.trim() || null,
            bpm: tempo >= 40 && tempo <= 200 ? tempo : null,
            key: brief.key.trim() || null,
            duration_s: seconds,
            instruments: ids.length > 0 ? ids : null,
            form: brief.songForm ? "song" : "auto",
            performance: brief.phrased ? "phrased" : "composer",
            focus: brief.songForm && brief.vocalFocus ? "vocal" : "instrumental",
            renderers:
              brief.sampledPiano && salamander?.available === true ? { piano: "salamander" } : {},
          });
        }
        return client.startGeneration({
          task: separate ? "vocals" : "music",
          source_id: separate ? usableReference : null,
          engine: "acestep",
          prompt,
          lyrics: brief.vocals === "none" ? "" : brief.lyrics,
          vocal_language: "en",
          vocal_kind: "lead",
          duration_s: seconds,
          fidelity: fidelity / 100,
          backend: "auto",
          reference_source_id: separate ? null : (usableReference ?? null),
          protect_edges: Boolean(windowInfo && protect && wantsVocals && usableReference),
        });
      })
      .then((job) => {
        setNote(
          `${composer ? "Composing" : "Generating"} ${String(seconds)} s` +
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
        </div>
        {/* Until the engine has answered, neither "ready" nor "unavailable" is known. */}
        <span
          className={`badge ${anyAvailable ? "ok" : caps ? "warn" : "info"}`}
          data-testid="create-status"
        >
          {anyAvailable ? "Generation ready" : caps ? "Generation unavailable" : "Checking…"}
        </span>
      </section>

      <section className="panel" aria-labelledby="brief-title">
        <h2 id="brief-title">Song brief</h2>
        <div className="row wrap">
          {(["Backing", "Song"] as const).map((mode) => (
            <button
              type="button"
              key={mode}
              className="secondary"
              onClick={() => {
                setBrief((b) => ({
                  ...b,
                  genre: "R&B",
                  tempo: String(ecoa.genres["R&B"]),
                  mood: "Smooth groove, warm piano chords, leave melodic space for the singer",
                  instruments: ["Piano"],
                  color: "",
                  engine: mode === "Backing" ? "composer" : "acestep",
                  vocals: mode === "Backing" ? "none" : "lead",
                  songForm: true,
                  phrased: true,
                  vocalFocus: true,
                  sampledPiano: true,
                }));
              }}
            >
              R&amp;B piano · {mode}
            </button>
          ))}
        </div>
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault();
          }}
        >
          <label>
            Description
            <textarea
              rows={3}
              maxLength={1500}
              value={brief.description}
              placeholder="Describe the sound, mood and instruments…"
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
                list="ecoa-genres"
                value={brief.genre}
                maxLength={80}
                onChange={(e) => {
                  set("genre", e.target.value);
                }}
              />
            </label>
            <label>
              Subgenre
              <input
                list="ecoa-genres"
                maxLength={60}
                value={brief.subgenre}
                onChange={(e) => {
                  set("subgenre", e.target.value);
                }}
                placeholder="Contemporary R&B"
              />
            </label>
          </div>
          <div className="field-pair">
            <label>
              Length (seconds)
              <input
                type="number"
                min={5}
                max={limit}
                value={brief.seconds}
                onChange={(e) => {
                  set("seconds", e.target.value);
                }}
                data-testid="create-seconds"
              />
            </label>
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
          </div>
          <div className="row wrap" aria-label="Length presets">
            {LENGTHS.map((length) => (
              <button
                key={length.label}
                type="button"
                className="secondary"
                aria-pressed={Number(brief.seconds) === length.seconds}
                onClick={() => {
                  set("seconds", String(length.seconds));
                }}
              >
                {length.label}
              </button>
            ))}
          </div>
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
              <LyricCheck client={client} lyrics={brief.lyrics} />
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
                    setLyricsNote(undefined);
                    client
                      .writeLyrics(
                        prompt.slice(0, 1940) +
                          (brief.direction === "worship"
                            ? ""
                            : brief.rhyme === "free"
                              ? ". Write free verse."
                              : `. Use ${brief.rhyme} rhymes and short singable lines.`),
                        "en",
                        brief.direction === "worship"
                          ? {
                              direction: "worship",
                              worship_style: brief.worshipStyle,
                              passage: brief.passage,
                              theme: brief.theme,
                              mood: brief.mood,
                              vocal_style: brief.vocalStyle,
                              instruments: brief.instruments.join(", ").toLowerCase(),
                            }
                          : undefined,
                      )
                      .then(setLyricsJob, fail);
                  }}
                  data-testid="create-write-lyrics"
                >
                  Write lyrics from the brief
                </button>
                {lyricsJob && ACTIVE.has(lyricsJob.state) && (
                  <span className="muted small">{lyricsJob.message ?? "Writing lyrics…"}</span>
                )}
              </div>
              {lyricsNote && (
                <p className="muted small" data-testid="create-lyrics-provenance">
                  {lyricsNote}
                </p>
              )}
              <details className="create-options">
                <summary>Lyrics &amp; voice settings</summary>
                <div className="stack">
                  {brief.direction === "none" && (
                    <label>
                      Rhyme in new lyrics
                      <select
                        value={brief.rhyme}
                        onChange={(e) => {
                          set("rhyme", e.target.value as Brief["rhyme"]);
                        }}
                      >
                        <option value="natural">Natural rhymes</option>
                        <option>AABB</option>
                        <option>ABAB</option>
                        <option value="free">Free verse</option>
                      </select>
                    </label>
                  )}
                  {brief.direction === "none" && (
                    <label>
                      Vocal style
                      <input
                        list="ecoa-voices"
                        maxLength={120}
                        value={brief.vocalStyle}
                        onChange={(e) => {
                          set("vocalStyle", e.target.value);
                        }}
                      />
                      <datalist id="ecoa-voices">
                        {Object.entries(ecoa.voices).map(([name, tags]) => (
                          <option key={name} value={tags}>
                            {name}
                          </option>
                        ))}
                      </datalist>
                    </label>
                  )}
                  <label>
                    Songwriting direction (optional)
                    <select
                      value={brief.direction}
                      onChange={(e) => {
                        set("direction", e.target.value as Brief["direction"]);
                        if (e.target.value === "worship" && !songwriting) {
                          client.songwritingOptions().then(setSongwriting, fail);
                        }
                      }}
                      data-testid="create-direction"
                    >
                      <option value="none">None</option>
                      <option value="worship">Christian / Worship / Psalm-inspired</option>
                    </select>
                  </label>
                  {brief.direction === "worship" && (
                    <div className="stack" data-testid="create-worship">
                      <label>
                        Style
                        <select
                          value={brief.worshipStyle}
                          onChange={(e) => {
                            set("worshipStyle", e.target.value);
                          }}
                          data-testid="create-worship-style"
                        >
                          {Object.entries(
                            songwriting?.worship_styles ?? { worship: "Worship" },
                          ).map(([id, label]) => (
                            <option key={id} value={id}>
                              {label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Book or psalm
                        <input
                          list="create-passages"
                          value={brief.passage}
                          maxLength={80}
                          onChange={(e) => {
                            set("passage", e.target.value);
                          }}
                          data-testid="create-passage"
                        />
                        <datalist id="create-passages">
                          {Object.entries(songwriting?.passages ?? {}).map(([name, theme]) => (
                            <option key={name} value={name}>
                              {theme}
                            </option>
                          ))}
                        </datalist>
                      </label>
                      <label>
                        Theme
                        <input
                          value={brief.theme}
                          maxLength={300}
                          placeholder="trust in God's guidance"
                          onChange={(e) => {
                            set("theme", e.target.value);
                          }}
                        />
                      </label>
                      <label>
                        Vocal style
                        <input
                          value={brief.vocalStyle}
                          maxLength={120}
                          placeholder="natural, expressive, clearly articulated"
                          onChange={(e) => {
                            set("vocalStyle", e.target.value);
                          }}
                        />
                      </label>
                      <p className="muted small">
                        Lyrics are written new, inspired by the passage; no Bible translation is
                        quoted. Lines that use well-known Scripture wording are listed after
                        writing.
                      </p>
                    </div>
                  )}
                </div>
              </details>
            </>
          )}
          <details className="create-options">
            <summary>Instruments, tempo &amp; key</summary>
            <div className="stack">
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
                    data-testid="create-tempo"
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
                    data-testid="create-key"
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
              <datalist id="ecoa-genres">
                {Object.keys(ecoa.genres).map((name) => (
                  <option key={name} value={name} />
                ))}
              </datalist>
              <fieldset className="chips">
                <legend>Instruments</legend>
                {INSTRUMENTS.map(({ label }) => (
                  <label key={label} className="check">
                    <input
                      type="checkbox"
                      checked={brief.instruments.includes(label)}
                      onChange={(e) => {
                        set(
                          "instruments",
                          e.target.checked
                            ? [...brief.instruments, label]
                            : brief.instruments.filter((i) => i !== label),
                        );
                      }}
                    />
                    {label}
                  </label>
                ))}
              </fieldset>
              {!composer && (
                <label>
                  Additional instrument (style prompt)
                  <input
                    list="ecoa-instruments"
                    maxLength={80}
                    value={brief.color}
                    onChange={(e) => {
                      set("color", e.target.value);
                    }}
                  />
                  <datalist id="ecoa-instruments">
                    {ecoa.instruments.map((name) => (
                      <option key={name} value={name} />
                    ))}
                  </datalist>
                </label>
              )}
            </div>
          </details>
          <details className="create-options">
            <summary>Engine &amp; performance</summary>
            <div className="stack">
              <div className="field-pair">
                <label>
                  Engine
                  <select
                    value={brief.engine}
                    onChange={(e) => {
                      set("engine", e.target.value as EngineChoice);
                    }}
                    data-testid="create-engine"
                  >
                    <option value="auto">Automatic</option>
                    <option value="composer">Structured Composition (separate tracks)</option>
                    <option value="acestep">AI Audio Generation (ACE-Step)</option>
                  </select>
                </label>
                <label>
                  Title
                  <input
                    value={brief.title}
                    maxLength={100}
                    placeholder="Optional"
                    onChange={(e) => {
                      set("title", e.target.value);
                    }}
                    data-testid="create-title"
                  />
                </label>
              </div>
              {composer && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={brief.songForm}
                    onChange={(e) => {
                      set("songForm", e.target.checked);
                    }}
                    data-testid="create-song-form"
                  />
                  Song form: introduction, verse, chorus and ending (to sing over later)
                </label>
              )}
              {composer && brief.songForm && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={brief.vocalFocus}
                    onChange={(e) => {
                      set("vocalFocus", e.target.checked);
                    }}
                    data-testid="create-vocal-focus"
                  />
                  Vocal focus: in the verse and the chorus the piano and the violin leave room for
                  the singer (played by phrase; the instrumental arrangement stays available)
                </label>
              )}
              {composer && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={brief.phrased}
                    onChange={(e) => {
                      set("phrased", e.target.checked);
                    }}
                    data-testid="create-phrased"
                  />
                  Play by phrase: dynamics, rubato, pedalling and vibrato follow the phrases (by
                  rule, not random)
                </label>
              )}
              {composer && salamander?.available === true && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={brief.sampledPiano}
                    onChange={(e) => {
                      set("sampledPiano", e.target.checked);
                    }}
                    data-testid="create-sampled-piano"
                  />
                  Sampled piano: Salamander Grand Piano (16 velocity layers; CC-BY 3.0, credit
                  Alexander Holm when published)
                </label>
              )}
            </div>
          </details>
        </form>
      </section>
      <aside className="create-rail">
        <section className="panel stack">
          <h2>Session</h2>
          {project?.lyrics && project.sources.length === 1 && project.sources[0]?.media && (
            <button
              type="button"
              className="secondary"
              onClick={() => {
                const src = project.sources[0];
                if (!src?.media) return;
                const ref = {
                  sourceId: src.id,
                  projectId: project.id,
                  projectName: project.name,
                  name: src.original_name,
                };
                storeReference(ref);
                setReference(ref);
                setFidelity(80);
                setSolo(false);
                setProtect(true);
                setBrief({
                  ...EMPTY,
                  title: project.name,
                  description:
                    "Warm piano chords supporting a single soulful singer, restrained fills between phrases, clean natural sound",
                  engine: "acestep",
                  genre: "R&B",
                  subgenre: "Contemporary R&B",
                  vocals: "lead",
                  lyrics: project.lyrics,
                  seconds: String(Math.min(480, src.media.frames / project.sample_rate)),
                });
              }}
            >
              Use project lyrics + sample · 80%
            </button>
          )}
          {usableReference && !composer && (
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
              disabled={!available || busy || prompt.length < 3 || needsLyrics || blocked}
              aria-describedby="generate-why"
              onClick={generate}
              data-testid="create-generate"
            >
              {composer ? "Compose" : "Generate"}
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
          {!caps ? (
            <p id="generate-why" className="muted small" data-testid="create-why">
              Asking the engine what is installed…
            </p>
          ) : !anyAvailable ? (
            <p id="generate-why" className="notice warn small" data-testid="create-why">
              There is no generative model installed.
              {music?.reason ? ` (${music.reason}.)` : ""}
            </p>
          ) : !available ? (
            <p id="generate-why" className="notice warn small" data-testid="create-why">
              {composer ? "Structured Composition" : "AI Audio Generation"} is not available:{" "}
              {(composer ? composition?.reason : music?.reason) ?? "not installed"}. Choose the
              other engine.
            </p>
          ) : (
            <p id="generate-why" className="muted small" data-testid="create-why">
              <strong data-testid="create-engine-used" title={why}>
                {composer ? "Structured Composition" : "AI Audio Generation (ACE-Step 1.5)"}
              </strong>{" "}
              {blocked
                ? "Choose AI Audio Generation for a reference or singing."
                : needsLyrics
                  ? "Add lyrics to start."
                  : separate
                    ? "Separate lead over the full recording."
                    : composer
                      ? `Editable instrument tracks · ${String(seconds)} s`
                      : `Stereo take · ${String(seconds)} s`}
              {composer && notComposable.length > 0 && ` Omitted: ${notComposable.join(", ")}.`}
              {project ? "" : " A new project is made to hold it."}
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
          {reading && (
            <div className="notice info small" data-testid="create-understood">
              <strong>How the brief is read</strong> (by a keyword reader, not a language model):{" "}
              {reading.understood.length > 0 ? reading.understood.join("; ") : "nothing specific"}.
              {reading.assumed.length > 0 && ` Assumed: ${reading.assumed.join("; ")}.`}
              {composer && (
                <>
                  {" "}
                  Planned form, about {Math.round(reading.planned_duration_s)} s at{" "}
                  {reading.duration_s === seconds ? "this" : "the described"} length:{" "}
                  {reading.sections.join(", ")}, final chord.
                </>
              )}
            </div>
          )}
        </section>
        <section className="panel" aria-labelledby="ref-title">
          <h2 id="ref-title">Reference</h2>
          {reference ? (
            <div className="stack" data-testid="create-reference">
              <p>
                <strong>{reference.name}</strong>
                {usableReference && brief.vocals === "lead" && !composer && (
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={solo}
                      onChange={(e) => {
                        setSolo(e.target.checked);
                      }}
                    />
                    Separate lead over the unchanged full sample. Style applies to singing only.
                  </label>
                )}
                {windowInfo && (
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={protect}
                      onChange={(e) => {
                        setProtect(e.target.checked);
                      }}
                    />
                    Guide vocals from {windowInfo.start_s} to {windowInfo.end_s} s.{" "}
                    {windowInfo.evidence}. Check the take by ear.
                  </label>
                )}
                {windowInfo === null && (
                  <p className="small muted">
                    No reliable vocal window. Analyze the sample or mark instrumental sections in
                    your lyrics.
                  </p>
                )}
                <br />
                <span className="muted small">from project {reference.projectName}</span>
              </p>
              {project?.id !== reference.projectId ? (
                <p className="muted small">That project is not open right now.</p>
              ) : (
                <p className="muted small">
                  AI Audio Generation makes the new music from this recording’s audio, at the
                  fidelity set in the brief.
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
              No reference chosen. On the Sample page, pick a recording and choose “Use as
              reference”.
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
          <details className="create-options">
            <summary>Installed tools</summary>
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
          </details>
        </section>
      </aside>

      {project && (
        <section className="panel full" aria-labelledby="create-takes-title">
          <h2 id="create-takes-title">Takes in “{project.name}”</h2>
          <TakeList
            client={client}
            project={project}
            generations={generations.data}
            tasks={["composition", "music"]}
            onChanged={() => {
              generations.refresh();
              onChanged();
            }}
            onError={setError}
            onAccepted={(take) => {
              if (take.parts) {
                // The piece is in the Editor as separate tracks: go there.
                onChanged();
                onNavigate("editor");
              } else {
                setNote("Added to the Editor on its own track.");
              }
            }}
          />
        </section>
      )}
    </div>
  );
}

function LyricCheck({ client, lyrics }: { client: EngineClient; lyrics: string }) {
  const [report, setReport] = useState<{ text: string; message: string }>();
  const [loading, setLoading] = useState(false);
  if (!lyrics.trim()) return null;
  return (
    <div className="lyric-check">
      <button
        type="button"
        className="secondary"
        disabled={loading}
        onClick={() => {
          setLoading(true);
          client
            .checkLyrics(lyrics)
            .then(
              (rows) => {
                const message = rows
                  .map(
                    (r) => r.ending + " · " + (r.rhyme ?? "?") + " · " + String(r.syllables ?? "?"),
                  )
                  .join("   /   ");
                setReport({ text: lyrics, message: message || "No English lines found." });
              },
              () => {
                setReport({
                  text: lyrics,
                  message: "English lyric check unavailable. Check the local CMU dictionary.",
                });
              },
            )
            .finally(() => {
              setLoading(false);
            });
        }}
      >
        Check English rhymes
      </button>
      {report?.text === lyrics && (
        <p className="small muted" role="status">
          Line ending · rhyme group · estimated syllables
          <br />
          {report.message}
        </p>
      )}
    </div>
  );
}
