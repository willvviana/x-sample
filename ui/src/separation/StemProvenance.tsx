import type { Stem } from "../api/client";
import { details, summarize } from "./provenance";

/** Badges and an expandable details list for one stem. */
export function StemProvenance({ stem }: { stem: Stem }) {
  const s = summarize(stem);
  return (
    <div className="stem-prov" data-testid="stem-provenance" data-stem-id={stem.id}>
      <span className="prov-badges">
        <span className={`badge ${s.originTone}`} data-testid="stem-origin">
          {s.origin}
        </span>
        <span className={`badge ${s.clearanceTone}`} data-testid="stem-clearance">
          {s.clearance}
        </span>
        <span className={`badge ${s.publishable ? "ok" : "info"}`} data-testid="stem-publishing">
          {s.publishing}
        </span>
      </span>
      {s.blockers.length > 0 && (
        <ul className="small muted prov-blockers" data-testid="stem-blockers">
          {s.blockers.map((b) => (
            <li key={b}>{b}</li>
          ))}
        </ul>
      )}
      <details data-testid="stem-details">
        <summary>Details of {stem.name}</summary>
        <dl className="prov-facts">
          {details(stem).map((f) => (
            <div key={f.label}>
              <dt>{f.label}</dt>
              <dd>{f.value}</dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}
