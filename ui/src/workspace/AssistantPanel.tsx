import { useState } from "react";

import type { AssistantPlan, AssistantReport, EngineClient } from "../api/client";

interface Props {
  client: EngineClient;
  playhead: number;
  clipId: string | undefined;
  selection: { trackId: string; start: number; end: number } | undefined;
  /** Called after a command changed the project, so it is read again. */
  onChanged: () => void;
}

const STATUS: Record<string, string> = {
  done: "Done",
  failed: "Failed",
  rolled_back: "Rolled back",
  not_run: "Not run",
};

/**
 * Typed commands for the editor (ADR-0015, first slice). The engine interprets the text with a
 * fixed grammar, shows the plan, and runs it only when the user says so. It is not a language
 * model and says so; what it cannot do is explained, never simulated.
 */
export function AssistantPanel({ client, playhead, clipId, selection, onChanged }: Props) {
  const [text, setText] = useState("");
  const [plan, setPlan] = useState<AssistantPlan>();
  const [report, setReport] = useState<AssistantReport>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  const fail = (e: unknown) => {
    setError(e instanceof Error ? e.message : String(e));
  };

  const makePlan = () => {
    const request = text.trim();
    if (!request || busy) return;
    setBusy(true);
    setError(undefined);
    setReport(undefined);
    client
      .assistantPlan({
        text: request,
        playhead,
        clip_id: clipId ?? null,
        selection: selection
          ? { track_id: selection.trackId, start: selection.start, end: selection.end }
          : null,
      })
      .then(setPlan)
      .catch(fail)
      .finally(() => {
        setBusy(false);
      });
  };

  const runPlan = () => {
    if (!plan || plan.steps.length === 0 || busy) return;
    setBusy(true);
    setError(undefined);
    client
      .assistantRun(plan.steps)
      .then((result) => {
        setReport(result);
        setPlan(undefined);
        onChanged();
      })
      .catch(fail)
      .finally(() => {
        setBusy(false);
      });
  };

  return (
    <section className="panel full" aria-labelledby="assistant-title" data-testid="assistant">
      <h2 id="assistant-title">Commands</h2>
      <p className="small muted" data-testid="assistant-kind">
        A rule-based command interpreter, not a language model. It understands: mute, solo and gain
        of tracks; add, rename or remove a track; split, trim, move, remove or unlink the selected
        clip; undo and redo. Anything else is refused with the reason.
      </p>
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          makePlan();
        }}
      >
        <input
          aria-label="Command"
          placeholder="For example: mute the stems, then set mix to -3 dB"
          value={text}
          maxLength={500}
          onChange={(e) => {
            setText(e.target.value);
            setPlan(undefined);
          }}
          data-testid="assistant-input"
        />
        <button type="submit" disabled={busy || text.trim() === ""} data-testid="assistant-plan">
          Plan
        </button>
      </form>

      {error && (
        <p className="notice bad" role="alert" data-testid="assistant-error">
          {error}
        </p>
      )}

      {plan && (
        <div data-testid="assistant-plan-result">
          {plan.clarification && (
            <p className="notice" role="status" data-testid="assistant-clarification">
              {plan.clarification}
            </p>
          )}
          {plan.unsupported.length > 0 && (
            <div className="notice bad" role="status" data-testid="assistant-unsupported">
              <p>Nothing was changed. This cannot be done:</p>
              <ul>
                {plan.unsupported.map((u) => (
                  <li key={u.text}>
                    <strong>{u.text}</strong>: {u.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {plan.steps.length > 0 && (
            <>
              <p className="small">Plan (nothing has been changed yet):</p>
              <ol data-testid="assistant-steps">
                {plan.steps.map((s, i) => (
                  <li key={i}>{s.summary}</li>
                ))}
              </ol>
              <button type="button" onClick={runPlan} disabled={busy} data-testid="assistant-run">
                Run {plan.steps.length} step{plan.steps.length === 1 ? "" : "s"}
              </button>
            </>
          )}
        </div>
      )}

      {report && (
        <div
          className={`notice ${report.status === "done" ? "ok" : "bad"}`}
          role="status"
          data-testid="assistant-report"
        >
          <p>
            {report.status === "done"
              ? "Done. The project now says:"
              : "Failed. Nothing was changed:"}
          </p>
          <ul>
            {report.results.map((r, i) => (
              <li key={i}>
                <strong>{STATUS[r.status] ?? r.status}</strong>: {r.summary || r.tool} ({r.detail})
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
