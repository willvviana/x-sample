import { phaseText, phaseTone, progressPercent, redactPaths } from "./phase";
import type { SeparationController } from "./useSeparation";

/**
 * A compact status area for one separation workflow. It shows what the engine reports and
 * nothing else: no path, no rights decision, no claim about what the model separates beyond
 * the engine's own note. S4b renders the same component inside the separation panel.
 */
export function SeparationStatus({ controller }: { controller: SeparationController }) {
  const { job, connection, modelNote, actionError } = controller;
  if (!job) return null;

  const tone = phaseTone(job);
  const active = job.phase === "processing";
  return (
    <div
      className={`separation-status tone-${tone}`}
      data-testid="separation-status"
      data-phase={job.phase}
    >
      <div className="separation-line">
        <span role="status" aria-live="polite" data-testid="separation-text">
          {phaseText(job)}
        </span>
        <span className="spacer" />
        {controller.canCancel && (
          <button
            type="button"
            className="secondary"
            onClick={controller.cancel}
            data-testid="separation-cancel"
          >
            Cancel
          </button>
        )}
        {controller.cancelling && active && (
          <button type="button" className="secondary" disabled data-testid="separation-cancelling">
            Cancelling…
          </button>
        )}
        {controller.canDismiss && (
          <button
            type="button"
            className="secondary"
            onClick={controller.dismiss}
            data-testid="separation-dismiss"
          >
            Dismiss
          </button>
        )}
      </div>
      {active && (
        <div
          className="progress"
          role="progressbar"
          aria-label="Separation progress"
          aria-valuenow={progressPercent(job)}
          data-testid="separation-progress"
        >
          <div className="bar" style={{ width: `${String(progressPercent(job))}%` }} />
        </div>
      )}
      <p className="muted small" data-testid="separation-model">
        Model {job.model_id}
        {modelNote ? ` · ${modelNote}` : ""}
      </p>
      {connection === "retrying" && (
        <p className="muted small" data-testid="separation-connection">
          Cannot reach the engine; trying again…
        </p>
      )}
      {connection === "lost" && (
        <p className="muted small" data-testid="separation-connection">
          The engine no longer has this job (it may have restarted). Check the project&apos;s stems.
        </p>
      )}
      {actionError && (
        <p className="notice bad" role="alert" data-testid="separation-action-error">
          {redactPaths(actionError)}
        </p>
      )}
    </div>
  );
}
