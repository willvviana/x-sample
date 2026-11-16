import type { EngineClient, ProjectView, Stem } from "../api/client";
import { StemProvenance } from "../separation/StemProvenance";
import { MasterStrip, PanControl, TrackEffects } from "./MixControls";
import {
  dbToGain,
  formatDb,
  MIN_DB,
  mixSummary,
  SLIDER_MAX_DB,
  sliderValue,
  type MixPatch,
  type Track,
} from "./mixer";

interface Props {
  client: EngineClient;
  project: ProjectView;
  apply: (action: () => Promise<unknown>) => Promise<void>;
  onMix: (trackId: string, patch: MixPatch) => void;
  stems?: readonly Stem[];
}

export function TrackList({ client, project, apply, onMix, stems = [] }: Props) {
  const summary = mixSummary(project.tracks);
  const stemOf = (trackId: string) => {
    const ids = new Set(
      project.clips.filter((c) => c.track_id === trackId).map((c) => c.source_id),
    );
    return stems.find((s) => ids.has(s.id));
  };
  return (
    <section className="panel" aria-labelledby="tracks-title" data-testid="tracks-panel">
      <div className="panel-head">
        <h2 id="tracks-title">Tracks</h2>
        <button type="button" onClick={() => void apply(() => client.addTrack())}>
          Add track
        </button>
      </div>
      <p className="small muted" role="status" data-testid="mix-summary">
        {summary.text}
      </p>
      <MasterStrip gain={project.master?.gain ?? 1} onMix={onMix} />
      <ul className="track-list">
        {project.tracks.map((track, index) => (
          <li key={track.id} data-testid="track-item" data-track-id={track.id}>
            <input
              // Re-mounted when the engine renames the track (assistant, another instrument).
              key={track.name}
              aria-label={`Name of ${track.name}`}
              defaultValue={track.name}
              maxLength={120}
              onBlur={(e) => {
                const name = e.target.value.trim();
                if (name && name !== track.name) {
                  void apply(() => client.patchTrack(track.id, { name }));
                }
              }}
            />
            <TrackMixer track={track} onMix={onMix} />
            <button
              type="button"
              className="secondary"
              aria-label={`Move track ${track.name} up`}
              disabled={index === 0}
              onClick={() => void apply(() => client.moveTrack(track.id, index - 1))}
              data-testid="track-up"
            >
              Up
            </button>
            <button
              type="button"
              className="secondary"
              aria-label={`Move track ${track.name} down`}
              disabled={index === project.tracks.length - 1}
              onClick={() => void apply(() => client.moveTrack(track.id, index + 1))}
              data-testid="track-down"
            >
              Down
            </button>
            <button
              type="button"
              className="secondary"
              aria-label={`Delete track ${track.name}`}
              disabled={project.tracks.length <= 1}
              onClick={() => void apply(() => client.deleteTrack(track.id))}
            >
              Delete
            </button>
            <TrackStem stem={stemOf(track.id)} />
            <TrackEffects track={track} onMix={onMix} />
          </li>
        ))}
      </ul>
      <p className="small muted">
        Mute silences a track. Solo plays only the soloed tracks (several may be soloed). A track
        that is both muted and soloed stays silent. Gain is in decibels. Pan turns down the opposite
        side. Each track has an equaliser, a compressor, a delay and a reverb, applied in that order
        after the track gain; the preview and the export use the same mix.
      </p>
    </section>
  );
}

function TrackMixer({
  track,
  onMix,
}: {
  track: Track;
  onMix: (trackId: string, patch: MixPatch) => void;
}) {
  const label = formatDb(track.gain);
  return (
    <div className="mixer" role="group" aria-label={`Mix controls for ${track.name}`}>
      <button
        type="button"
        className={`toggle${track.muted ? " on mute-on" : ""}`}
        aria-pressed={track.muted}
        aria-label={`Mute ${track.name}`}
        data-testid={`mute-${track.id}`}
        onClick={() => {
          onMix(track.id, { muted: !track.muted });
        }}
      >
        Mute
      </button>
      <button
        type="button"
        className={`toggle${track.solo ? " on solo-on" : ""}`}
        aria-pressed={track.solo}
        aria-label={`Solo ${track.name}`}
        data-testid={`solo-${track.id}`}
        onClick={() => {
          onMix(track.id, { solo: !track.solo });
        }}
      >
        Solo
      </button>
      <label className="gain">
        <input
          type="range"
          min={MIN_DB}
          max={SLIDER_MAX_DB}
          step={0.5}
          value={sliderValue(track.gain)}
          aria-label={`Gain of ${track.name}`}
          aria-valuetext={label}
          data-testid={`gain-${track.id}`}
          onChange={(e) => {
            onMix(track.id, { gain: dbToGain(Number(e.currentTarget.value)) });
          }}
        />
        <output className="gain-readout" data-testid={`gain-readout-${track.id}`}>
          {label}
        </output>
      </label>
      <PanControl track={track} onMix={onMix} />
      <button
        type="button"
        className="secondary"
        aria-label={`Reset gain of ${track.name} to 0 dB`}
        data-testid={`gain-reset-${track.id}`}
        disabled={track.gain === 1}
        onClick={() => {
          onMix(track.id, { gain: 1 });
        }}
      >
        0 dB
      </button>
    </div>
  );
}

function TrackStem({ stem }: { stem: Stem | undefined }) {
  return stem ? <StemProvenance stem={stem} /> : null;
}
