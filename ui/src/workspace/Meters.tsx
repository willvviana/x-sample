import type { RenderLevels, Track } from "../api/client";

interface Props {
  levels: RenderLevels | undefined;
  tracks: Track[];
  rate: number;
  /** Seconds into the playing preview (null when stopped). */
  elapsed: number | null;
}

const FLOOR = -60;

function Bar({ label, db, testId }: { label: string; db: number; testId: string }) {
  const fill = Math.max(0, Math.min(1, (db - FLOOR) / -FLOOR));
  const tone = db > -1 ? "hot" : db > -6 ? "warm" : "";
  return (
    <div className="meter" data-testid={testId} data-db={db.toFixed(1)}>
      <span className="meter-name">{label}</span>
      <progress className={tone} max={1} value={fill} aria-label={`${label} level`} />
      <span className="meter-value">{db <= FLOOR ? "−∞" : db.toFixed(1)}</span>
    </div>
  );
}

/**
 * Playback meters: peak levels the engine measured while rendering the preview that is playing
 * (50 ms windows; tracks after their gain, pan and effects, the master after the master gain).
 * The browser only looks up the window under the playhead.
 */
export function Meters({ levels, tracks, rate, elapsed }: Props) {
  if (!levels || elapsed === null) return null;
  const at = Math.floor((elapsed * rate) / levels.hop);
  const index = Math.min(levels.windows - 1, Math.max(0, at % Math.max(1, levels.windows)));
  const value = (row: number[] | undefined) => row?.[index] ?? -90;
  return (
    <div className="meters" aria-label="Playback levels" data-testid="meters">
      <Bar label="Master L" db={value(levels.master[0])} testId="meter-master-l" />
      <Bar label="Master R" db={value(levels.master[1])} testId="meter-master-r" />
      {tracks.map((t) => (
        <Bar key={t.id} label={t.name} db={value(levels.tracks[t.id])} testId={`meter-${t.id}`} />
      ))}
    </div>
  );
}
