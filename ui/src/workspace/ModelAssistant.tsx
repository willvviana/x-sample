import { useEffect, useRef, useState } from "react";

import type {
  AssistantAsk,
  AssistantCapabilities,
  AssistantExecution,
  EngineClient,
} from "../api/client";

interface Props {
  client: EngineClient;
  playhead: number;
  selection: { trackId: string; start: number; end: number } | undefined;
  /** Called after the plan changed the project, so it is read again. */
  onChanged: () => void;
}

const KIND_NOTE: Record<string, string> = {
  revise: "makes a take to listen to and accept",
  export: "starts an export",
  save: "saves the project",
};

/**
 * Requests in plain language (ADR-0028). A local language model proposes actions from a fixed
 * list; the engine checks them against the project; the user reads the plan, can untick steps,
 * and only then runs it. Edits are one undo step. The model cannot do anything else.
 */
export function ModelAssistant({ client, playhead, selection, onChanged }: Props) {
  const [caps, setCaps] = useState<AssistantCapabilities>();
  const [text, setText] = useState("");
  const [answer, setAnswer] = useState<AssistantAsk>();
  const [skip, setSkip] = useState<Set<number>>(new Set());
  const [result, setResult] = useState<AssistantExecution>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [backend, setBackend] = useState<"vulkan" | "cpu">("vulkan");
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    client.assistantCapabilities().then(setCaps, () => undefined);
    return () => {
      alive.current = false;
    };
  }, [client]);

  const fail = (e: unknown) => {
    setError(e instanceof Error ? e.message : String(e));
    setBusy(false);
  };

  const poll = (id: string) => {
    client.assistantAnswer(id).then((a) => {
      if (!alive.current) return;
      setAnswer(a);
      if (a.state === "queued" || a.state === "running") {
        window.setTimeout(() => {
          poll(id);
        }, 500);
        return;
      }
      setBusy(false);
      if (a.state !== "succeeded") setError(a.error ?? `The request ${a.state}`);
    }, fail);
  };

  const ask = () => {
    const request = text.trim();
    if (!request || busy) return;
    setBusy(true);
    setError(undefined);
    setResult(undefined);
    setAnswer(undefined);
    setSkip(new Set());
    client
      .assistantAsk({
        text: request,
        playhead,
        backend,
        selection: selection
          ? { track_id: selection.trackId, start: selection.start, end: selection.end }
          : null,
      })
      .then((a) => {
        setAnswer(a);
        poll(a.id);
      }, fail);
  };

  const plan = answer?.plan;
  const chosen = plan ? plan.steps.filter((_s, i) => !skip.has(i)).length : 0;

  const run = () => {
    if (!answer?.plan_id || chosen === 0 || busy) return;
    setBusy(true);
    setError(undefined);
    client.assistantExecute(answer.plan_id, [...skip]).then((r) => {
      setResult(r);
      setAnswer(undefined);
      setBusy(false);
      onChanged();
    }, fail);
  };

  const available = caps?.model.available ?? false;
  return (
    <section className="panel full" aria-labelledby="model-assistant-title" data-testid="llm">
      <h2 id="model-assistant-title">Assistant</h2>
      {caps && (
        <p className="small muted" data-testid="llm-kind">
          {available
            ? `${caps.model.name} (${caps.model.license}) through ${caps.model.runtime}, on this computer. It proposes changes from a fixed list of actions; nothing changes until you run the plan, and edits can be undone.`
            : `The local language model is not installed: ${caps.model.problem ?? ""}`}
        </p>
      )}
      {available && (
        <form
          className="row llm-request"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <input
            aria-label="Request"
            placeholder="For example: make the drums quieter and add some reverb to the violin"
            value={text}
            maxLength={1000}
            onChange={(e) => {
              setText(e.target.value);
            }}
            data-testid="llm-input"
          />
          <select
            aria-label="Run the model on"
            value={backend}
            onChange={(e) => {
              setBackend(e.target.value === "cpu" ? "cpu" : "vulkan");
            }}
          >
            <option value="vulkan">GPU</option>
            <option value="cpu">CPU</option>
          </select>
          <button type="submit" disabled={busy || text.trim() === ""} data-testid="llm-ask">
            Ask
          </button>
        </form>
      )}

      {answer && (answer.state === "queued" || answer.state === "running") && (
        <p className="small" role="status" data-testid="llm-progress">
          {answer.message || "Thinking"}…
        </p>
      )}
      {error && (
        <p className="notice bad" role="alert" data-testid="llm-error">
          {error}
        </p>
      )}

      {plan && (
        <div data-testid="llm-plan">
          {plan.reply && <p data-testid="llm-reply">{plan.reply}</p>}
          {plan.problems.length > 0 && (
            <div className="notice bad" role="status" data-testid="llm-problems">
              <p>Left out:</p>
              <ul>
                {plan.problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </div>
          )}
          {plan.steps.length > 0 ? (
            <>
              <p className="small">Plan (nothing has been changed yet):</p>
              <ol data-testid="llm-steps">
                {plan.steps.map((s, i) => (
                  <li key={i} className={s.consequential ? "warn" : undefined}>
                    <label className="plan-step">
                      <input
                        type="checkbox"
                        checked={!skip.has(i)}
                        onChange={() => {
                          const next = new Set(skip);
                          if (next.has(i)) next.delete(i);
                          else next.add(i);
                          setSkip(next);
                        }}
                      />{" "}
                      {s.summary}
                      {KIND_NOTE[s.kind] && <span className="muted"> ({KIND_NOTE[s.kind]})</span>}
                      {s.consequential && <strong> Check this step.</strong>}
                    </label>
                  </li>
                ))}
              </ol>
              <button
                type="button"
                onClick={run}
                disabled={busy || chosen === 0}
                data-testid="llm-run"
              >
                Run {chosen} step{chosen === 1 ? "" : "s"}
              </button>{" "}
              <button
                type="button"
                onClick={() => {
                  setAnswer(undefined);
                }}
              >
                Discard
              </button>
              <p className="small muted">
                {plan.interpreter}
                {answer.seconds != null ? `, ${answer.seconds.toFixed(1)} s` : ""}
                {answer.notes.length > 0 ? `. ${answer.notes.join(" ")}` : ""}
              </p>
            </>
          ) : (
            <p className="small muted">No changes proposed.</p>
          )}
        </div>
      )}

      {result && (
        <div
          className={`notice ${result.report?.status === "failed" ? "bad" : "ok"}`}
          role="status"
          data-testid="llm-result"
        >
          {result.report && (
            <>
              <p>
                {result.report.status === "done"
                  ? "Done (one undo step). The project now says:"
                  : "Failed. Nothing was changed:"}
              </p>
              <ul>
                {result.report.results.map((r, i) => (
                  <li key={i}>
                    {r.summary || r.tool}: {r.detail}
                  </li>
                ))}
              </ul>
            </>
          )}
          {result.jobs.map((j, i) => (
            <p key={i}>
              {j.summary}:{" "}
              {j.error ??
                (j.kind === "revise"
                  ? "started; the take appears in the AI studio's takes to accept or discard"
                  : "started; the file appears under Exports")}
            </p>
          ))}
          {result.saved && <p>Project saved.</p>}
        </div>
      )}
    </section>
  );
}
