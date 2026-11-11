import { useCallback, useEffect, useId, useRef, useState } from "react";

import type { EngineClient, ProjectView, Stem } from "../api/client";
import {
  backendState,
  BACKENDS,
  eligibleSources,
  KIND_LABEL,
  licenseSummary,
  modelKind,
  NO_MODEL_TEXT,
  pick,
  publishingAvailability,
  PURPOSE_LABEL,
  PURPOSES,
  purposeVerdict,
  startBlockers,
  type Backend,
  type Purpose,
} from "./options";
import { isTerminal, phaseText, phaseTone, redactPaths } from "./phase";
import { SeparationStatus } from "./SeparationStatus";
import { StemProvenance } from "./StemProvenance";
import { StemPlacement } from "./StemPlacement";
import { useSourceStems, type ModelsState, type PanelPrefs } from "./usePanel";
import type { SeparationController } from "./useSeparation";

interface Props {
  client: EngineClient;
  project: ProjectView;
  models: ModelsState;
  prefs: PanelPrefs;
  controller: SeparationController;
  /** The engine's rights view of the project's stems. */
  stems: readonly Stem[];
  /** Where stems are placed by default. */
  playhead: number;
  /** Called after stems were placed, so the project is read again. */
  onPlaced: () => void;
}

/**
 * The separation panel: choose an original source, a model and a purpose, start, and follow the
 * run in the shared status area. It shows what the engine reports (flags, notes, verdicts,
 * backend details, refusals) and decides nothing itself. It never names what a model's output
 * contains beyond the stem names the engine returns.
 */
export function SeparationPanel({
  client,
  project,
  models,
  prefs,
  controller,
  stems: projectStems,
  playhead,
  onPlaced,
}: Props) {
  const bodyId = useId();
  const modelList = models.list?.models ?? [];

  const sources = eligibleSources(project.sources);
  const chosenSource = prefs.source?.projectId === project.id ? prefs.source.id : undefined;
  const source = pick(sources, chosenSource);
  const model = pick(modelList, prefs.modelId);
  const publishing = publishingAvailability(modelList);
  const purpose: Purpose =
    prefs.purpose === "publishing" && !publishing.available ? "local_edit" : prefs.purpose;
  const backend: Backend = backendState(model, prefs.backend).usable ? prefs.backend : "cpu";

  const { job, connection } = controller;
  const running = job !== undefined && !isTerminal(job) && connection !== "lost";

  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string>();
  const startSent = useRef(false);
  const projectIdRef = useRef(project.id);
  const trackRef = useRef(controller.track);
  useEffect(() => {
    projectIdRef.current = project.id;
    trackRef.current = controller.track;
  });

  const blockers = startBlockers({ source, model, purpose, backend, running, starting });
  const verdict = purposeVerdict(model, purpose);

  const start = useCallback(() => {
    if (!source || !model || startSent.current) return;
    startSent.current = true;
    setStarting(true);
    setStartError(undefined);
    const startedIn = project.id;
    client
      .startSeparation(source.id, { model_id: model.id, purpose, backend })
      .then((created) => {
        // Follow the job from its first moment, so a run that ends within one poll is not missed.
        if (projectIdRef.current === startedIn) trackRef.current(created.id);
      })
      .catch((error: unknown) => {
        if (projectIdRef.current !== startedIn) return;
        setStartError(
          redactPaths(error instanceof Error ? error.message : "Starting the separation failed."),
        );
      })
      .finally(() => {
        startSent.current = false;
        setStarting(false);
      });
  }, [backend, client, model, project.id, purpose, source]);

  const promotedJob = job?.phase === "promoted" ? job.id : undefined;
  // Stems also arrive, change and disappear without this panel having followed a run (another
  // tab, a run too short to be discovered, a removal). Every edit of the project raises its
  // revision, so any change re-reads the list; the number of sources is not used as a proxy.
  const stems = useSourceStems(
    client,
    project.id,
    source?.id,
    `${promotedJob ?? ""}/${String(project.revision)}`,
  );

  const open = prefs.open;
  return (
    <aside
      className={open ? "sep-dock open" : "sep-dock closed"}
      aria-label="Separation"
      data-testid="separation-panel"
      data-open={open}
    >
      <div className="sep-head">
        <button
          type="button"
          className="secondary sep-toggle"
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={() => {
            prefs.set({ open: !open });
          }}
          data-testid="separation-toggle"
        >
          {open ? "Hide separation" : "Separation"}
        </button>
        {!open && job && (
          <>
            <span
              className={`sep-dot tone-${phaseTone(job)}`}
              data-testid="separation-rail-status"
              data-phase={job.phase}
              aria-hidden="true"
            />
            {/* The status area is folded away, so its text is announced from here. */}
            <span className="sr-only" role="status" aria-live="polite">
              {phaseText(job)}
            </span>
          </>
        )}
      </div>

      <div id={bodyId} className="sep-body" hidden={!open}>
        <h2 className="sep-title">Separation</h2>

        {models.status === "loading" && <p className="muted small">Loading models…</p>}
        {models.status === "error" && (
          <div className="notice bad" role="alert" data-testid="separation-models-error">
            <p>Could not load the separation models: {models.error}</p>
            <button type="button" className="secondary" onClick={models.reload}>
              Try again
            </button>
          </div>
        )}
        {models.status === "ready" && modelList.length === 0 && (
          <p className="muted" data-testid="separation-no-models">
            {NO_MODEL_TEXT}
          </p>
        )}

        {modelList.length > 0 && (
          <form
            className="stack"
            onSubmit={(event) => {
              event.preventDefault();
              if (blockers.length === 0) start();
            }}
          >
            {sources.length === 0 ? (
              <p className="muted small" data-testid="separation-no-source">
                This project has no audio that can be separated.
              </p>
            ) : (
              <label>
                Source
                <select
                  value={source?.id ?? ""}
                  onChange={(event) => {
                    prefs.set({ source: { projectId: project.id, id: event.target.value } });
                  }}
                  data-testid="separation-source"
                >
                  {sources.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.original_name}
                    </option>
                  ))}
                </select>
              </label>
            )}

            <label>
              Model
              <select
                value={model?.id ?? ""}
                onChange={(event) => {
                  prefs.set({ modelId: event.target.value });
                }}
                data-testid="separation-model-select"
              >
                {modelList.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </label>

            {model && (
              <dl className="sep-info" data-testid="separation-model-info">
                <dt>Kind</dt>
                <dd
                  data-testid="separation-model-kind"
                  data-kind={modelKind(model)}
                  className={model.test_double ? "kind-double" : undefined}
                >
                  {KIND_LABEL[modelKind(model)]}
                </dd>
                <dt>Stems</dt>
                <dd data-testid="separation-model-stems">{model.stems.join(", ")}</dd>
                <dt>Licence</dt>
                <dd data-testid="separation-model-license">{licenseSummary(model)}</dd>
                {model.note && (
                  <>
                    <dt>Note</dt>
                    <dd data-testid="separation-model-note">{redactPaths(model.note)}</dd>
                  </>
                )}
                <dt>Backends</dt>
                <dd data-testid="separation-model-backends">
                  {BACKENDS.map((id) => {
                    const state = backendState(model, id);
                    return (
                      <span key={id} className="sep-backend">
                        {id}: {state.usable ? "available" : "not available"}
                        {state.reason ? ` (${redactPaths(state.reason)})` : ""}
                      </span>
                    );
                  })}
                </dd>
              </dl>
            )}

            <fieldset className="sep-purpose">
              <legend>Purpose</legend>
              {PURPOSES.map((p) => {
                const unavailable = p === "publishing" && !publishing.available;
                return (
                  <label key={p} className="check">
                    <input
                      type="radio"
                      name="separation-purpose"
                      value={p}
                      checked={purpose === p}
                      disabled={unavailable}
                      onChange={() => {
                        prefs.set({ purpose: p });
                      }}
                      aria-describedby={unavailable ? `${bodyId}-publishing` : undefined}
                      data-testid={`separation-purpose-${p}`}
                    />
                    {PURPOSE_LABEL[p]}
                  </label>
                );
              })}
              {!publishing.available && (
                <p
                  id={`${bodyId}-publishing`}
                  className="muted small"
                  data-testid="separation-publishing-note"
                >
                  {publishing.reason}
                </p>
              )}
              {model && !verdict.allowed && (
                <ul className="notice warn" data-testid="separation-purpose-reasons">
                  {verdict.reasons.map((reason) => (
                    <li key={reason}>{redactPaths(reason)}</li>
                  ))}
                </ul>
              )}
            </fieldset>

            <label>
              Backend
              <select
                value={backend}
                onChange={(event) => {
                  prefs.set({ backend: event.target.value as Backend });
                }}
                data-testid="separation-backend"
              >
                {BACKENDS.map((id) => (
                  <option key={id} value={id} disabled={!backendState(model, id).usable}>
                    {id}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="submit"
              disabled={blockers.length > 0}
              aria-describedby={blockers.length > 0 ? `${bodyId}-blockers` : undefined}
              data-testid="separation-start"
            >
              Start separation
            </button>
            {blockers.length > 0 && (
              <ul
                id={`${bodyId}-blockers`}
                className="muted small sep-blockers"
                data-testid="separation-start-blockers"
              >
                {blockers.map((reason) => (
                  <li key={reason}>{redactPaths(reason)}</li>
                ))}
              </ul>
            )}
            {startError && (
              <p className="notice bad" role="alert" data-testid="separation-start-error">
                {startError}
              </p>
            )}
          </form>
        )}

        <SeparationStatus controller={controller} />

        {modelList.length > 0 && source && (
          <section aria-label="Stems in this project" data-testid="separation-stems">
            <h3 className="sep-sub">Stems of {source.original_name}</h3>
            {stems.error && (
              <p className="notice bad" role="alert">
                {stems.error}
              </p>
            )}
            {stems.stems.length === 0 && !stems.error && (
              <p className="muted small" data-testid="separation-stems-empty">
                None yet.
              </p>
            )}
            <ul className="sep-stems">
              {stems.stems.map((stem) => (
                <li key={stem.id} data-testid="separation-stem">
                  <strong>{stem.name}</strong>
                  <StemProvenance stem={stem} />
                </li>
              ))}
            </ul>
          </section>
        )}
        {source && (
          <StemPlacement
            client={client}
            project={project}
            source={source}
            stems={projectStems}
            playhead={playhead}
            onPlaced={onPlaced}
          />
        )}
      </div>
    </aside>
  );
}
