import { useCallback, useEffect, useState } from "react";

import type { CompositionInfo, EngineClient, ProjectView } from "../api/client";

/** "harmony": a third above the lead, written from it (no model), in the chorus only or in
 * every sung section; "backing": ACE-Step's backing vocals (experimental: they tend to double
 * the lead and sound like an echo). */
type Kind = "lead" | "harmony-chorus" | "harmony-all" | "backing";
const KIND_LABEL: Record<Kind, string> = {
  lead: "Lead vocal",
  "harmony-chorus": "Harmony",
  "harmony-all": "Harmony",
  backing: "Harmonies",
};

interface Props {
  client: EngineClient;
  project: ProjectView;
  onError: (message: string) => void;
}

/**
 * One instrument of a Structured Composition at a time (ADR-0026 addendum): a new version of a
 * part (optionally only in some sections), another instrument in its place, or an added
 * instrument. Each makes a take in the AI studio; nothing changes until it is accepted, and the
 * replaced version stays in the project for undo. Removing an instrument is removing its track.
 */
export function CompositionPanel({ client, project, onError }: Props) {
  const [comps, setComps] = useState<CompositionInfo[]>([]);
  const [sections, setSections] = useState<Record<string, number[]>>({});
  const [instrument, setInstrument] = useState<Record<string, string>>({});
  const [started, setStarted] = useState<string>();
  // Lyrics being edited, per piece; saved to the project (one undo step) before singing.
  const [lyrics, setLyrics] = useState<Record<string, string>>({});
  const [voice, setVoice] = useState<"female" | "male" | "any">("female");
  const [kind, setKind] = useState<Kind>("lead");
  // Vocal-first arrangement (ADR-0034): how the instruments behave while the singer sings.
  const [pianoUnder, setPianoUnder] = useState(0.5);
  const [violinUnder, setViolinUnder] = useState<"sustain" | "silent" | "as_written">("sustain");
  const [answers, setAnswers] = useState(true);
  const [front, setFront] = useState(0.5);

  const load = useCallback(() => {
    client.compositions().then(setComps, () => {
      setComps([]);
    });
  }, [client]);

  // The parts follow the project: read them again whenever it changes.
  useEffect(load, [load, project.revision]);

  if (comps.length === 0) return null;

  const start = (body: Parameters<EngineClient["reviseComposition"]>[0], label: string) => {
    setStarted(undefined);
    client.reviseComposition(body).then(
      () => {
        setStarted(`${label}: writing and rendering. The take appears in the AI studio.`);
      },
      (e: unknown) => {
        onError(e instanceof Error ? e.message : String(e));
      },
    );
  };

  const fail = (e: unknown) => {
    onError(e instanceof Error ? e.message : String(e));
  };

  const sing = (c: CompositionInfo) => {
    const text = lyrics[c.composition_id] ?? (project.lyrics || c.lyrics_template);
    const part = c.parts[0];
    if (!part) return;
    setStarted(undefined);
    client
      .saveLyrics(text)
      .then(() =>
        client.singComposition({
          source_id: part.source_id,
          lyrics: text,
          voice,
          vocal_kind: kind.startsWith("harmony") ? "harmony" : (kind as "lead" | "backing"),
          harmony: "above",
          sections: kind === "harmony-chorus" ? ["Chorus"] : [],
          prompt: "",
          backend: "auto",
        }),
      )
      .then(() => {
        setStarted(
          kind.startsWith("harmony")
            ? "Harmony: written from the lead vocal (a few seconds). The take appears in the AI studio to listen to and accept."
            : `${KIND_LABEL[kind]}: ACE-Step is singing (about 1-2 minutes on the GPU). The take appears in the AI studio to listen to and accept.`,
        );
      }, fail);
  };

  const arrange = (c: CompositionInfo, mode: "vocal" | "instrumental") => {
    const part = c.parts[0];
    if (!part) return;
    setStarted(undefined);
    const body =
      mode === "vocal"
        ? {
            source_id: part.source_id,
            mode,
            piano_under_voice: pianoUnder,
            violin_under_voice: violinUnder,
            violin_answers: answers,
            vocal_front: front,
          }
        : { source_id: part.source_id, mode };
    client.arrangeComposition(body).then(() => {
      setStarted(
        mode === "vocal"
          ? "Arranging around the singer: every part is rendered again (under a minute). The take appears in the AI studio; accepting it replaces the instrument parts."
          : "Arranging as written: every part is rendered again. The take appears in the AI studio.",
      );
    }, fail);
  };

  return (
    <section className="panel full" aria-labelledby="composition-title" data-testid="composition">
      <h2 id="composition-title">Composition parts</h2>
      <p className="small muted">
        Rule-based, from the stored score (not a neural model). Each change is a take to listen to
        and accept; the other instruments stay exactly as they are.
      </p>
      {comps.map((c) => (
        <div key={c.composition_id} data-testid="composition-piece">
          <p>
            <strong>{c.title}</strong> · {c.key} · {c.bpm} bpm
          </p>
          <ul className="plain">
            {c.parts.map((part) => {
              const chosen = sections[part.source_id] ?? [];
              const other = instrument[part.source_id] ?? c.instruments_available[0] ?? "";
              return (
                <li key={part.source_id} data-testid="composition-part">
                  <strong>{part.name}</strong>{" "}
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      start(
                        { source_id: part.source_id, action: "regenerate", sections: chosen },
                        `New ${part.name.toLowerCase()}`,
                      );
                    }}
                    data-testid="composition-regenerate"
                  >
                    New version{chosen.length ? ` of ${String(chosen.length)} section(s)` : ""}
                  </button>{" "}
                  <select
                    aria-label={`Sections for ${part.name}`}
                    multiple
                    size={1}
                    value={chosen.map(String)}
                    onChange={(e) => {
                      setSections({
                        ...sections,
                        [part.source_id]: [...e.target.selectedOptions].map((o) => Number(o.value)),
                      });
                    }}
                  >
                    {c.sections.map((s) => (
                      <option key={String(s.index)} value={String(s.index)}>
                        {String(s.name)}
                      </option>
                    ))}
                  </select>{" "}
                  {c.instruments_available.length > 0 && (
                    <>
                      <select
                        aria-label={`Instrument instead of ${part.name}`}
                        value={other}
                        onChange={(e) => {
                          setInstrument({ ...instrument, [part.source_id]: e.target.value });
                        }}
                      >
                        {c.instruments_available.map((i) => (
                          <option key={i}>{i}</option>
                        ))}
                      </select>{" "}
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => {
                          start(
                            { source_id: part.source_id, action: "replace", instrument: other },
                            `${part.name} as ${other}`,
                          );
                        }}
                        data-testid="composition-replace"
                      >
                        Play with this instead
                      </button>
                    </>
                  )}
                </li>
              );
            })}
          </ul>
          <div className="vocals" data-testid="composition-vocals">
            <label htmlFor={`lyrics-${c.composition_id}`}>
              Lyrics (one [section] tag per part of the piece; untagged sections stay instrumental)
            </label>
            <textarea
              id={`lyrics-${c.composition_id}`}
              rows={8}
              value={lyrics[c.composition_id] ?? (project.lyrics || c.lyrics_template)}
              onChange={(e) => {
                setLyrics({ ...lyrics, [c.composition_id]: e.target.value });
              }}
              data-testid="composition-lyrics"
            />
            <p>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  client
                    .saveLyrics(lyrics[c.composition_id] ?? (project.lyrics || c.lyrics_template))
                    .then(() => {
                      setStarted("Lyrics saved in the project.");
                    }, fail);
                }}
                data-testid="composition-save-lyrics"
              >
                Save lyrics
              </button>{" "}
              <select
                aria-label="Voice"
                value={voice}
                onChange={(e) => {
                  setVoice(e.target.value as "female" | "male" | "any");
                }}
                data-testid="composition-voice"
              >
                <option value="female">Female voice</option>
                <option value="male">Male voice</option>
                <option value="any">Any voice</option>
              </select>{" "}
              <select
                aria-label="Vocal part"
                value={kind}
                onChange={(e) => {
                  setKind(e.target.value as Kind);
                }}
                data-testid="composition-vocal-kind"
              >
                <option value="lead">Lead vocal</option>
                <option value="harmony-chorus">
                  Harmony in the chorus (a third above the lead)
                </option>
                <option value="harmony-all">Harmony in every sung section</option>
                <option value="backing">Backing vocals by ACE-Step (experimental)</option>
              </select>{" "}
              <button
                type="button"
                onClick={() => {
                  sing(c);
                }}
                data-testid="composition-sing"
              >
                Sing the lyrics
              </button>
            </p>
            <p className="small muted">
              ACE-Step 1.5 sings the lead over the piece as it is in the project, on its own track
              once accepted. A harmony is written from the accepted lead (a third above it, in the
              key; experimental). ACE-Step&apos;s own backing vocals tend to double the lead. Pitch
              and placement are measured; whether every word is sung as written is not verified.
            </p>
          </div>
          <fieldset className="arrangement" data-testid="composition-arrangement">
            <legend>Arrangement around the vocal</legend>
            <label>
              Piano while the singer sings{" "}
              <select
                value={String(pianoUnder)}
                onChange={(e) => {
                  setPianoUnder(Number(e.target.value));
                }}
                data-testid="arrangement-piano"
              >
                <option value="0">As written</option>
                <option value="0.5">Out of the voice&apos;s register</option>
                <option value="0.7">Lighter</option>
                <option value="1">Lightest</option>
              </select>
            </label>{" "}
            <label>
              Violin while the singer sings{" "}
              <select
                value={violinUnder}
                onChange={(e) => {
                  setViolinUnder(e.target.value as "sustain" | "silent" | "as_written");
                }}
                data-testid="arrangement-violin"
              >
                <option value="sustain">Soft held notes</option>
                <option value="silent">Rests</option>
                <option value="as_written">As written</option>
              </select>
            </label>{" "}
            <label>
              <input
                type="checkbox"
                checked={answers}
                onChange={(e) => {
                  setAnswers(e.target.checked);
                }}
                data-testid="arrangement-answers"
              />{" "}
              Violin answers between phrases
            </label>{" "}
            <label>
              Singer in front{" "}
              <select
                value={String(front)}
                onChange={(e) => {
                  setFront(Number(e.target.value));
                }}
                data-testid="arrangement-front"
              >
                <option value="0">No mix change</option>
                <option value="0.5">Instruments step back a little</option>
                <option value="0.85">Instruments step back more</option>
              </select>
            </label>
            <p>
              <button
                type="button"
                onClick={() => {
                  arrange(c, "vocal");
                }}
                data-testid="arrangement-vocal"
              >
                Arrange around the vocal
              </button>{" "}
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  arrange(c, "instrumental");
                }}
                data-testid="arrangement-instrumental"
              >
                Instrumental arrangement (as written)
              </button>
            </p>
            <p className="small muted">
              By rule from the same score: the key, tempo and harmony stay, and the written score is
              never lost. The singer&apos;s phrases are estimated from the accepted lead vocal (or
              from the sung sections when there is none yet). Listening decides whether it works.
            </p>
          </fieldset>
          {c.instruments_available.length > 0 && c.parts[0] && (
            <p>
              <select
                aria-label="Instrument to add"
                value={instrument[c.composition_id] ?? c.instruments_available[0]}
                onChange={(e) => {
                  setInstrument({ ...instrument, [c.composition_id]: e.target.value });
                }}
              >
                {c.instruments_available.map((i) => (
                  <option key={i}>{i}</option>
                ))}
              </select>{" "}
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  const added = instrument[c.composition_id] ?? c.instruments_available[0] ?? "";
                  start(
                    { source_id: c.parts[0]?.source_id ?? "", action: "add", instrument: added },
                    `Add ${added}`,
                  );
                }}
                data-testid="composition-add"
              >
                Add instrument
              </button>
            </p>
          )}
        </div>
      ))}
      {started && (
        <p className="small" role="status" data-testid="composition-started">
          {started}
        </p>
      )}
    </section>
  );
}
