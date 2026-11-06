import { useEffect, useId, useRef, useState } from "react";

import type { EngineClient, ProjectView, Stem } from "../api/client";
import { formatPosition } from "../workspace/time";
import { placementSample, stemRuns, type PlaceAt } from "./groups";
import { redactPaths } from "./phase";

type Source = ProjectView["sources"][number];

interface Props {
  client: EngineClient;
  project: ProjectView;
  /** The original source whose stems are offered. */
  source: Source;
  /** The engine's rights view of the project's stems, for the badges. */
  stems: readonly Stem[];
  playhead: number;
  onPlaced: () => void;
}

interface Message {
  tone: "ok" | "bad";
  text: string;
}

const MAX_ITEMS = 16; // the placement API's limit

/**
 * Puts the stems of one separation run on the timeline with one atomic request. Alignment is the
 * engine's: every clip gets the same start, `source_in = 0` and the full length. This component
 * re-reads the stems and the project before it asks, sends one request per click, and ignores an
 * answer that arrives after another project was opened.
 */
export function StemPlacement({ client, project, source, stems, playhead, onPlaced }: Props) {
  const ids = useId();
  const runs = stemRuns(project, source.id).filter((r) => r.stems.length > 0);
  const [at, setAt] = useState<PlaceAt>("playhead");
  const [withOriginal, setWithOriginal] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<Message>();
  const sent = useRef(false);
  const latest = useRef({ projectId: project.id, playhead, at, withOriginal });
  useEffect(() => {
    latest.current = { projectId: project.id, playhead, at, withOriginal };
  });

  if (runs.length === 0) return null;
  const rate = project.sample_rate;
  const originalOnTimeline = project.clips.some((c) => c.source_id === source.id);

  const place = async (runKey: string) => {
    const run = runs.find((r) => r.key === runKey);
    if (!run || sent.current) return;
    sent.current = true; // a second click while the request is in flight does nothing
    setBusy(true);
    setMessage(undefined);
    const startedIn = project.id;
    const same = () => latest.current.projectId === startedIn;
    try {
      const wanted = run.unplaced.map((s) => s.id);
      const [fresh, view] = await Promise.all([
        client.stems({ sourceId: source.id }),
        client.currentProject(),
      ]);
      if (!same() || view?.id !== startedIn) return;

      const present = new Map(fresh.stems.map((s) => [s.id, s]));
      const onTimeline = new Set(view.clips.map((c) => c.source_id));
      if (wanted.some((id) => present.get(id)?.parent_source_id !== source.id)) {
        setMessage({
          tone: "bad",
          text: "Some of these stems are no longer in this project. Nothing was added.",
        });
        return;
      }
      if (wanted.some((id) => onTimeline.has(id))) {
        setMessage({
          tone: "bad",
          text: "Some of these stems are already on the timeline. Nothing was added.",
        });
        return;
      }
      const items = [
        ...(latest.current.withOriginal ? [{ source_id: source.id }] : []),
        ...wanted.map((id) => ({ source_id: id })),
      ];
      if (items.length === 0 || items.length > MAX_ITEMS) {
        setMessage({ tone: "bad", text: "There is nothing to add, or too much to add at once." });
        return;
      }
      const sample = placementSample(latest.current.at, latest.current.playhead);
      const result = await client.placeSources(items, sample);
      if (!same()) return;
      const stemCount = result.placed.filter((p) => p.stem !== null).length;
      setMessage({
        tone: "ok",
        text: `Added ${String(stemCount)} ${stemCount === 1 ? "stem" : "stems"} at ${formatPosition(sample, rate)}.`,
      });
      onPlaced();
    } catch (error) {
      if (same()) {
        setMessage({
          tone: "bad",
          text: redactPaths(error instanceof Error ? error.message : "Adding the stems failed."),
        });
      }
    } finally {
      sent.current = false;
      if (same()) setBusy(false);
    }
  };

  return (
    <section aria-label="Add stems to the timeline" data-testid="stem-placement">
      <h3 className="sep-sub">Add stems to the timeline</h3>
      <fieldset className="sep-purpose">
        <legend>Start position</legend>
        <label className="check">
          <input
            type="radio"
            name={`${ids}-at`}
            checked={at === "playhead"}
            onChange={() => {
              setAt("playhead");
            }}
            data-testid="place-at-playhead"
          />
          At the playhead ({formatPosition(Math.max(0, Math.round(playhead)), rate)})
        </label>
        <label className="check">
          <input
            type="radio"
            name={`${ids}-at`}
            checked={at === "start"}
            onChange={() => {
              setAt("start");
            }}
            data-testid="place-at-start"
          />
          At the start of the project (sample 0)
        </label>
      </fieldset>
      <label className="check">
        <input
          type="checkbox"
          checked={withOriginal}
          disabled={originalOnTimeline}
          onChange={(event) => {
            setWithOriginal(event.target.checked);
          }}
          aria-describedby={`${ids}-loud`}
          data-testid="place-original"
        />
        Also add the original recording
      </label>
      <p id={`${ids}-loud`} className="muted small" data-testid="place-original-note">
        {originalOnTimeline
          ? "The original is already on the timeline."
          : "Playing the original together with its stems adds up their levels and can be louder than either, or clip."}
      </p>
      <ul className="sep-stems">
        {runs.map((run) => {
          const info = run.stems.map((s) => stems.find((x) => x.id === s.id));
          const testDouble = info.some((s) => s?.test_double);
          const localOnly = info.some((s) => s && !s.publishable);
          const placed = run.stems.length - run.unplaced.length;
          return (
            <li key={run.key} data-testid="stem-run" data-run={run.key}>
              <span>
                <strong>{run.label}</strong>{" "}
                <span className="muted small">
                  {placed} of {run.stems.length} on the timeline
                </span>
              </span>
              {testDouble && <span className="badge warn">test double</span>}
              {localOnly && <span className="badge info">local use only</span>}
              <button
                type="button"
                className="secondary"
                disabled={busy || run.unplaced.length === 0}
                onClick={() => {
                  void place(run.key);
                }}
                data-testid="place-stems"
              >
                {run.unplaced.length === 0
                  ? "All on the timeline"
                  : `Add ${String(run.unplaced.length)} ${run.unplaced.length === 1 ? "stem" : "stems"}`}
              </button>
            </li>
          );
        })}
      </ul>
      {message && (
        <p
          className={message.tone === "ok" ? "notice ok" : "notice bad"}
          role={message.tone === "ok" ? "status" : "alert"}
          data-testid="place-message"
        >
          {message.text}
        </p>
      )}
    </section>
  );
}
