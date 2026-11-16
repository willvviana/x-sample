import type { ProjectView } from "../api/client";
import {
  dbToGain,
  effectsOf,
  effectsSummary,
  formatDb,
  formatPan,
  MASTER,
  MIN_DB,
  NEUTRAL_EFFECTS,
  SLIDER_MAX_DB,
  sliderValue,
  type Effects,
  type MixPatch,
  type Track,
} from "./mixer";

type OnMix = (trackId: string, patch: MixPatch) => void;
type Clip = ProjectView["clips"][number];

function Slider(props: {
  label: string;
  testid: string;
  value: number;
  min: number;
  max: number;
  step: number;
  text: string;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  return (
    <label className="fx-slider">
      <span>{props.label}</span>
      <input
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        disabled={props.disabled}
        aria-valuetext={props.text}
        data-testid={props.testid}
        onChange={(e) => {
          props.onChange(Number(e.currentTarget.value));
        }}
      />
      <output>{props.text}</output>
    </label>
  );
}

const db = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(1)} dB`;
const percent = (v: number) => (v <= 0 ? "off" : `${Math.round(v * 100).toString()}%`);

export function PanControl({ track, onMix }: { track: Track; onMix: OnMix }) {
  return (
    <label className="gain">
      <span className="small">Pan</span>
      <input
        type="range"
        className="pan"
        min={-100}
        max={100}
        step={5}
        value={Math.round(track.pan * 100)}
        aria-label={`Pan of ${track.name}`}
        aria-valuetext={formatPan(track.pan)}
        data-testid={`pan-${track.id}`}
        onChange={(e) => {
          onMix(track.id, { pan: Number(e.currentTarget.value) / 100 });
        }}
      />
      <output className="pan-readout" data-testid={`pan-readout-${track.id}`}>
        {formatPan(track.pan)}
      </output>
    </label>
  );
}

export function TrackEffects({ track, onMix }: { track: Track; onMix: OnMix }) {
  const fx = effectsOf(track);
  const id = track.id;
  const set = (next: Effects) => {
    onMix(id, { effects: next });
  };
  return (
    <details className="fx full" data-testid={`fx-${id}`}>
      <summary data-testid={`fx-summary-${id}`}>{effectsSummary(fx)}</summary>
      <div className="fx-grid" role="group" aria-label={`Effects of ${track.name}`}>
        <fieldset>
          <legend>Equaliser</legend>
          {(
            [
              ["low_db", "Low (below 250 Hz)"],
              ["mid_db", "Mid (around 1 kHz)"],
              ["high_db", "High (above 4 kHz)"],
            ] as const
          ).map(([key, label]) => (
            <Slider
              key={key}
              label={label}
              testid={`eq-${key.replace("_db", "")}-${id}`}
              value={fx.eq[key]}
              min={-12}
              max={12}
              step={0.5}
              text={db(fx.eq[key])}
              onChange={(v) => {
                set({ ...fx, eq: { ...fx.eq, [key]: v } });
              }}
            />
          ))}
        </fieldset>
        <fieldset>
          <legend>
            <label className="check">
              <input
                type="checkbox"
                checked={fx.compressor.enabled}
                data-testid={`comp-on-${id}`}
                onChange={(e) => {
                  set({ ...fx, compressor: { ...fx.compressor, enabled: e.target.checked } });
                }}
              />
              Compressor
            </label>
          </legend>
          <Slider
            label="Threshold"
            testid={`comp-threshold-${id}`}
            value={fx.compressor.threshold_db}
            min={-48}
            max={0}
            step={1}
            text={db(fx.compressor.threshold_db)}
            disabled={!fx.compressor.enabled}
            onChange={(v) => {
              set({ ...fx, compressor: { ...fx.compressor, threshold_db: v } });
            }}
          />
          <Slider
            label="Ratio"
            testid={`comp-ratio-${id}`}
            value={fx.compressor.ratio}
            min={1}
            max={10}
            step={0.5}
            text={`${fx.compressor.ratio.toFixed(1)} : 1`}
            disabled={!fx.compressor.enabled}
            onChange={(v) => {
              set({ ...fx, compressor: { ...fx.compressor, ratio: v } });
            }}
          />
          <Slider
            label="Make-up gain"
            testid={`comp-makeup-${id}`}
            value={fx.compressor.makeup_db}
            min={0}
            max={12}
            step={0.5}
            text={db(fx.compressor.makeup_db)}
            disabled={!fx.compressor.enabled}
            onChange={(v) => {
              set({ ...fx, compressor: { ...fx.compressor, makeup_db: v } });
            }}
          />
        </fieldset>
        <fieldset>
          <legend>Delay</legend>
          <Slider
            label="Amount"
            testid={`delay-mix-${id}`}
            value={fx.delay.mix}
            min={0}
            max={1}
            step={0.05}
            text={percent(fx.delay.mix)}
            onChange={(v) => {
              set({ ...fx, delay: { ...fx.delay, mix: v } });
            }}
          />
          <Slider
            label="Time"
            testid={`delay-time-${id}`}
            value={fx.delay.time_ms}
            min={50}
            max={1000}
            step={10}
            text={`${fx.delay.time_ms.toFixed(0)} ms`}
            onChange={(v) => {
              set({ ...fx, delay: { ...fx.delay, time_ms: v } });
            }}
          />
          <Slider
            label="Repeats"
            testid={`delay-feedback-${id}`}
            value={fx.delay.feedback}
            min={0}
            max={0.85}
            step={0.05}
            text={`${Math.round(fx.delay.feedback * 100).toString()}%`}
            onChange={(v) => {
              set({ ...fx, delay: { ...fx.delay, feedback: v } });
            }}
          />
        </fieldset>
        <fieldset>
          <legend>Reverb</legend>
          <Slider
            label="Amount"
            testid={`reverb-mix-${id}`}
            value={fx.reverb.mix}
            min={0}
            max={1}
            step={0.05}
            text={percent(fx.reverb.mix)}
            onChange={(v) => {
              set({ ...fx, reverb: { ...fx.reverb, mix: v } });
            }}
          />
          <Slider
            label="Size"
            testid={`reverb-size-${id}`}
            value={fx.reverb.size}
            min={0}
            max={1}
            step={0.05}
            text={`${(0.6 + 2.4 * fx.reverb.size).toFixed(1)} s`}
            onChange={(v) => {
              set({ ...fx, reverb: { ...fx.reverb, size: v } });
            }}
          />
        </fieldset>
      </div>
      <button
        type="button"
        className="secondary"
        data-testid={`fx-reset-${id}`}
        onClick={() => {
          set(NEUTRAL_EFFECTS);
        }}
      >
        Switch all effects off
      </button>
    </details>
  );
}

export function MasterStrip({ gain, onMix }: { gain: number; onMix: OnMix }) {
  const label = formatDb(gain);
  return (
    <div className="mixer master" role="group" aria-label="Master">
      <strong>Master</strong>
      <label className="gain">
        <input
          type="range"
          min={MIN_DB}
          max={SLIDER_MAX_DB}
          step={0.5}
          value={sliderValue(gain)}
          aria-label="Master gain"
          aria-valuetext={label}
          data-testid="master-gain"
          onChange={(e) => {
            onMix(MASTER, { gain: dbToGain(Number(e.currentTarget.value)) });
          }}
        />
        <output className="gain-readout" data-testid="master-gain-readout">
          {label}
        </output>
      </label>
      <span className="small muted">Applied to the whole mix, in the preview and in exports.</span>
    </div>
  );
}

/** Level and fades of the selected clip. Fades are given in seconds and stored in samples. */
export function ClipMixBar(props: {
  clip: Clip | undefined;
  rate: number;
  disabled: boolean;
  onChange: (body: { gain?: number; fade_in?: number; fade_out?: number }) => void;
}) {
  const { clip, rate } = props;
  if (!clip) return null;
  const seconds = (frames: number) => Math.round((frames / rate) * 100) / 100;
  const longest = Math.floor((clip.duration / rate) * 100) / 100;
  const fade = (key: "fade_in" | "fade_out", label: string) => (
    <label className="small">
      {label}
      <input
        type="number"
        min={0}
        max={longest}
        step={0.1}
        key={`${clip.id}-${key}-${clip[key].toString()}`}
        defaultValue={seconds(clip[key])}
        disabled={props.disabled}
        data-testid={`clip-${key.replace("_", "-")}`}
        onBlur={(e) => {
          const value = Math.max(0, Math.round(Number(e.currentTarget.value) * rate));
          if (Number.isFinite(value) && value !== clip[key]) props.onChange({ [key]: value });
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }}
      />
      s
    </label>
  );
  return (
    <div className="edit-bar row" role="group" aria-label="Selected clip" data-testid="clip-mix">
      <span className="small">Selected clip:</span>
      <label className="gain small">
        Gain
        <input
          type="range"
          min={MIN_DB}
          max={SLIDER_MAX_DB}
          step={0.5}
          value={sliderValue(clip.gain)}
          disabled={props.disabled}
          aria-valuetext={formatDb(clip.gain)}
          data-testid="clip-gain"
          onChange={(e) => {
            props.onChange({ gain: dbToGain(Number(e.currentTarget.value)) });
          }}
        />
        <output className="gain-readout" data-testid="clip-gain-readout">
          {formatDb(clip.gain)}
        </output>
      </label>
      {fade("fade_in", "Fade in")}
      {fade("fade_out", "Fade out")}
    </div>
  );
}
