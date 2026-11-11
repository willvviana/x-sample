import type { Stem } from "../api/client";

// What the page says about where a stem came from and what may be done with it. Every fact comes
// from the engine's stem listing; nothing is inferred here, and the test double is never described
// as a separation of voices or instruments.

export interface Fact {
  label: string;
  value: string;
}

export interface StemSummary {
  /** One line for the badge: what produced the stem. */
  origin: string;
  originTone: "warn" | "info";
  clearance: string;
  clearanceTone: "ok" | "warn" | "bad";
  publishing: string;
  publishable: boolean;
  blockers: string[];
}

const CLEARANCE: Record<
  Stem["license"]["clearance"],
  { text: string; tone: "ok" | "warn" | "bad" }
> = {
  cleared: { text: "Model license cleared", tone: "ok" },
  unresolved: { text: "Model license unresolved", tone: "warn" },
  restricted: { text: "Model license restricted", tone: "bad" },
};

export function summarize(stem: Stem): StemSummary {
  const origin = stem.test_double
    ? "Test double, not real separation"
    : `Separated by ${stem.provenance.model_id} ${stem.provenance.model_version}`;
  const clearance = CLEARANCE[stem.license.clearance];
  return {
    origin,
    originTone: stem.test_double ? "warn" : "info",
    clearance: clearance.text,
    clearanceTone: clearance.tone,
    publishing: stem.publishable ? "Can be published" : "Local use only",
    publishable: stem.publishable,
    blockers: stem.publishing_blockers,
  };
}

const short = (hash: string) => (hash.length > 16 ? `${hash.slice(0, 16)}…` : hash);

/** The details drawer: model identity, backend, overlap, hashes, integrity and the license terms. */
export function details(stem: Stem): Fact[] {
  const p = stem.provenance;
  const lic = stem.license;
  const facts: Fact[] = [
    {
      label: "Kind",
      value: stem.test_double ? "Test double (not a real separator)" : "Model output",
    },
    { label: "Model", value: `${p.model_id} ${p.model_version}` },
    { label: "Model identity", value: p.model_identity },
    { label: "Backend", value: p.backend },
    { label: "Segment", value: `${String(p.segment_samples)} samples` },
    { label: "Overlap", value: `${String(Math.round(p.overlap * 100))}%` },
    {
      label: "Re-sum error",
      value: p.resum_error_db === null ? "not measured" : `${p.resum_error_db.toFixed(1)} dB`,
    },
    { label: "Parent", value: stem.parent_name ?? stem.parent_source_id },
    { label: "Parent audio hash", value: short(p.parent_pcm_sha256) },
    { label: "File checksum", value: short(stem.sha256) },
    {
      label: "Integrity",
      value: stem.integrity.detail
        ? `${stem.integrity.status}: ${stem.integrity.detail}`
        : stem.integrity.status,
    },
    { label: "Created", value: p.created_at },
    { label: "Weights license", value: lic.weights_license },
    { label: "Commercial use", value: lic.commercial_use },
    { label: "Redistribution", value: lic.redistribution },
    { label: "Training data", value: lic.training_data },
    { label: "Outputs", value: lic.outputs },
    { label: "License checked", value: lic.checked_on },
  ];
  if (lic.notes) facts.push({ label: "License notes", value: lic.notes });
  return facts;
}
