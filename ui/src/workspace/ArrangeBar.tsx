import { useState } from "react";

import type { Clip, Track } from "../api/client";

interface Props {
  clip: Clip | undefined;
  tracks: Track[];
  rate: number;
  playhead: number;
  /** The copied clip, if any (Ctrl+C or Copy). */
  copied: Clip | undefined;
  disabled: boolean;
  onCopy: () => void;
  onDuplicate: () => void;
  onPaste: (trackId: string) => void;
  onMoveToTrack: (trackId: string) => void;
  onCrossfade: (samples: number) => void;
}

/**
 * Arranging the selected clip: duplicate, copy and paste at the playhead, move to another
 * track, and a crossfade into the clip that follows it. The engine does each edit (one undo
 * step); this bar only says which.
 */
export function ArrangeBar(props: Props) {
  const { clip, tracks, rate, copied } = props;
  const [target, setTarget] = useState<string>();
  const [seconds, setSeconds] = useState("0.5");
  const others = tracks.filter((t) => t.id !== clip?.track_id);
  const chosen =
    target && tracks.some((t) => t.id === target) ? target : (clip?.track_id ?? tracks[0]?.id);
  const fade = Math.round(Number(seconds) * rate);
  return (
    <div className="row" role="toolbar" aria-label="Arrange clip" data-testid="arrange-bar">
      <button
        type="button"
        className="secondary"
        disabled={!clip || props.disabled}
        onClick={props.onDuplicate}
        data-testid="clip-duplicate"
      >
        Duplicate
      </button>
      <button
        type="button"
        className="secondary"
        disabled={!clip || props.disabled}
        onClick={props.onCopy}
        data-testid="clip-copy"
      >
        Copy
      </button>
      <select
        aria-label="Track to paste or move to"
        value={chosen ?? ""}
        onChange={(e) => {
          setTarget(e.target.value);
        }}
        data-testid="arrange-track"
      >
        {tracks.map((t) => (
          <option key={t.id} value={t.id}>
            {t.name}
          </option>
        ))}
      </select>
      <button
        type="button"
        className="secondary"
        disabled={!copied || !chosen || props.disabled}
        onClick={() => {
          if (chosen) props.onPaste(chosen);
        }}
        title={copied ? `Paste at ${(props.playhead / rate).toFixed(2)} s` : "Copy a clip first"}
        data-testid="clip-paste"
      >
        Paste at playhead
      </button>
      <button
        type="button"
        className="secondary"
        disabled={
          !clip || !chosen || chosen === clip.track_id || others.length === 0 || props.disabled
        }
        onClick={() => {
          if (chosen) props.onMoveToTrack(chosen);
        }}
        data-testid="clip-move-track"
      >
        Move to this track
      </button>
      <label className="inline">
        Crossfade
        <input
          type="number"
          min={0.01}
          max={30}
          step={0.05}
          value={seconds}
          onChange={(e) => {
            setSeconds(e.target.value);
          }}
          aria-label="Crossfade length in seconds"
          data-testid="crossfade-seconds"
        />
        s
      </label>
      <button
        type="button"
        className="secondary"
        disabled={!clip || !(fade > 0) || props.disabled}
        onClick={() => {
          props.onCrossfade(fade);
        }}
        title="Into the clip that starts where this one ends, on the same track"
        data-testid="clip-crossfade"
      >
        Crossfade into next clip
      </button>
    </div>
  );
}
