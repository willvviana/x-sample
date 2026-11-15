import { useEffect, useState } from "react";

import type { ProjectView } from "../api/client";
import { loadReference, storeReference, type Reference, type StudioPage } from "./pages";

interface Props {
  project: ProjectView | undefined;
  onNavigate: (page: StudioPage) => void;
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
  seconds: "60",
  instruments: [],
  vocals: "none",
  lyrics: "",
};
const BRIEF_KEY = "xsample.create.brief";
const INSTRUMENTS = ["Drums", "Bass", "Guitar", "Piano", "Synth", "Strings", "Brass", "Percussion"];

/** What the brief would need from the engine, and what the engine has today. */
const CAPABILITIES: readonly { name: string; detail: string }[] = [
  { name: "Generate music from a description", detail: "No generative music model is installed." },
  { name: "Generate or add instruments", detail: "No instrument model is installed." },
  {
    name: "Generate or replace vocals and lyrics",
    detail: "No voice or lyrics model is installed.",
  },
  { name: "Transform genre", detail: "No style-transfer model is installed." },
  {
    name: "Follow a reference recording",
    detail: "Needs a generative model; analysis alone works.",
  },
  {
    name: "Separate stems for editing",
    detail: "No separation model with cleared rights is installed for normal editing.",
  },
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

/**
 * The Create page collects a brief for new music. The engine has no generative model, so nothing
 * here produces audio: the brief is kept in this browser and Generate says why it is off.
 */
export function CreatePage({ project, onNavigate }: Props) {
  const [brief, setBrief] = useState<Brief>(loadBrief);
  const [reference, setReference] = useState<Reference | undefined>(loadReference);

  useEffect(() => {
    try {
      window.localStorage.setItem(BRIEF_KEY, JSON.stringify(brief));
    } catch {
      // The brief then lasts only as long as the page.
    }
  }, [brief]);

  const set = <K extends keyof Brief>(key: K, value: Brief[K]) => {
    setBrief((b) => ({ ...b, [key]: value }));
  };

  return (
    <div className="workspace page-create" data-testid="create-page">
      <section className="panel full page-head">
        <div>
          <h2>Create</h2>
          <p className="muted small">
            Describe the music you want. The brief is saved in this browser only; it is not sent
            anywhere.
          </p>
        </div>
        <span className="badge warn" data-testid="create-status">
          Generation unavailable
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
              maxLength={2000}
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
                max={600}
                value={brief.seconds}
                onChange={(e) => {
                  set("seconds", e.target.value);
                }}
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
            >
              <option value="none">None (instrumental)</option>
              <option value="lead">Lead vocal</option>
              <option value="lead and backing">Lead and backing vocals</option>
            </select>
          </label>
          {brief.vocals !== "none" && (
            <label>
              Lyrics
              <textarea
                rows={4}
                maxLength={4000}
                value={brief.lyrics}
                onChange={(e) => {
                  set("lyrics", e.target.value);
                }}
              />
            </label>
          )}
          <div className="row">
            <button
              type="button"
              disabled
              aria-describedby="generate-why"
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
          <p id="generate-why" className="notice warn small" data-testid="create-why">
            Generate is off: X-Sample has no generative model installed, and it does not call any
            online service. Nothing is generated or simulated here.
          </p>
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
            {project?.id !== reference.projectId && (
              <p className="muted small">That project is not open right now.</p>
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

        <h3 className="spaced">What is missing</h3>
        <ul className="capabilities" data-testid="create-capabilities">
          {CAPABILITIES.map((c) => (
            <li key={c.name}>
              <span>{c.name}</span>
              <span className="badge warn">unavailable</span>
              <span className="muted small full">{c.detail}</span>
            </li>
          ))}
        </ul>
        <p className="muted small">
          Available today: import and record audio, analyse tempo, key, chords and structure, and
          edit on the multitrack timeline. Analysis accuracy on real recordings is still below
          target.
        </p>
      </section>
    </div>
  );
}
