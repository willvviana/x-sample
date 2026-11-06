import type { ProjectView, SeparationModel } from "../api/client";

/**
 * What the separation panel may offer, derived from what the engine reports and nothing else.
 * No rights decision lives here: the engine's verdicts are shown and respected, never predicted.
 * Pure functions, no React and no I/O.
 */

export type Purpose = "local_edit" | "publishing";
export type Backend = "cpu" | "directml";
export type Source = ProjectView["sources"][number];

export const PURPOSES: readonly Purpose[] = ["local_edit", "publishing"];
export const BACKENDS: readonly Backend[] = ["cpu", "directml"];

export const PURPOSE_LABEL: Record<Purpose, string> = {
  local_edit: "Edit locally",
  publishing: "Publishing",
};

export const NO_MODEL_TEXT = "No separation model is installed.";

/** Original audio only: a stem is never offered as input, nor is a source that is not usable. */
export function eligibleSources(sources: readonly Source[]): Source[] {
  return sources.filter((s) => s.origin !== "separation" && !s.derived && s.status === "ok");
}

/** The chosen id when it is still on offer, otherwise the first one (or undefined). */
export function pick<T extends { id: string }>(items: readonly T[], id: string | undefined) {
  return items.find((item) => item.id === id) ?? items[0];
}

export type ModelKind = "test_double" | "separation" | "unverified";

/** Real separation, development test double, or neither: taken from the engine's own flags. */
export function modelKind(model: SeparationModel): ModelKind {
  if (model.test_double) return "test_double";
  return model.genuine_separation ? "separation" : "unverified";
}

export const KIND_LABEL: Record<ModelKind, string> = {
  test_double: "Development test double. Not real separation.",
  separation: "Separation model",
  unverified: "Separation not verified",
};

const WORDS: Record<string, string> = {
  cleared: "cleared",
  unresolved: "unresolved",
  restricted: "restricted",
  confirmed: "confirmed",
};

function word(value: string): string {
  return WORDS[value] ?? value;
}

/** One line of licensing status, in the engine's own terms. */
export function licenseSummary(model: SeparationModel): string {
  const l = model.license;
  return `Clearance ${word(l.clearance)} · commercial use ${word(l.commercial_use)} · weights ${word(l.weights_license)}`;
}

export interface Verdict {
  allowed: boolean;
  reasons: string[];
}

/** The engine's verdict for a purpose. Missing means not allowed: never assume permission. */
export function purposeVerdict(model: SeparationModel | undefined, purpose: Purpose): Verdict {
  const verdict = model?.license.purposes[purpose];
  if (verdict) return { allowed: verdict.allowed, reasons: verdict.reasons };
  return {
    allowed: false,
    reasons: [model ? "The engine gave no verdict for this purpose." : NO_MODEL_TEXT],
  };
}

export interface Availability {
  available: boolean;
  /** Why it is unavailable; empty when available. */
  reason: string;
}

/**
 * Publishing is offered only when some installed model both is cleared for it by the engine
 * and has commercial use confirmed. Otherwise the reason says what is missing.
 */
export function publishingAvailability(models: readonly SeparationModel[]): Availability {
  if (models.length === 0) return { available: false, reason: NO_MODEL_TEXT };
  const cleared = models.some(
    (m) => purposeVerdict(m, "publishing").allowed && m.license.commercial_use === "confirmed",
  );
  if (cleared) return { available: true, reason: "" };
  return {
    available: false,
    reason:
      "Publishing needs a model whose commercial-use rights are verified. No installed model has that, " +
      "so publishing is unavailable. Saving and editing on this computer is not affected.",
  };
}

export interface BackendState {
  usable: boolean;
  /** The engine's detail, or why the backend cannot be chosen. */
  reason: string;
}

/** CPU is the reference. DirectML must be both supported and verified for the model. */
export function backendState(model: SeparationModel | undefined, backend: Backend): BackendState {
  const entry = model?.backends.find((b) => b.id === backend);
  if (!model || !entry) {
    return { usable: false, reason: "The engine does not report this backend for the model." };
  }
  const usable =
    backend === "cpu"
      ? entry.supported_by_model
      : entry.supported_by_model && entry.verified_for_model;
  return { usable, reason: entry.detail };
}

export interface StartInput {
  source: Source | undefined;
  model: SeparationModel | undefined;
  purpose: Purpose;
  backend: Backend;
  /** A separation is being followed and has not reached an outcome. */
  running: boolean;
  /** The start request is in flight. */
  starting: boolean;
}

/** Everything that stops Start, in the order a person would fix it. Empty means ready. */
export function startBlockers(input: StartInput): string[] {
  const out: string[] = [];
  if (!input.source) out.push("This project has no audio that can be separated.");
  if (!input.model) out.push(NO_MODEL_TEXT);
  if (input.model) {
    const verdict = purposeVerdict(input.model, input.purpose);
    if (!verdict.allowed) {
      out.push(
        ...(verdict.reasons.length > 0
          ? verdict.reasons
          : [`${PURPOSE_LABEL[input.purpose]} is not allowed for this model.`]),
      );
    }
    // The verdict alone is not enough for publishing: this model's commercial use must be
    // confirmed by the engine too.
    if (
      input.purpose === "publishing" &&
      verdict.allowed &&
      input.model.license.commercial_use !== "confirmed"
    ) {
      out.push("The engine has not confirmed commercial-use rights for this model.");
    }
    const backend = backendState(input.model, input.backend);
    if (!backend.usable) out.push(`${input.backend} cannot be used: ${backend.reason}`);
  }
  if (input.running) out.push("A separation is already running.");
  else if (input.starting) out.push("Starting…");
  return out;
}
