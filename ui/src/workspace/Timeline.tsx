import { useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";

import type { Clip, EngineClient, ProjectView, Stem } from "../api/client";
import { displayRows, licenseNote, type StemGroup } from "../separation/groups";
import type { BeatGrid } from "./AnalysisPanel";
import { describe, healthMap, stateLabel, type Health } from "./health";
import { clamp, formatPosition } from "./time";
import { usePeaks } from "./usePeaks";

export interface Selection {
  trackId: string;
  start: number;
  end: number;
}

interface Props {
  client: EngineClient;
  project: ProjectView;
  playhead: number;
  selection: Selection | undefined;
  selectedClipId: string | undefined;
  onPlayhead: (sample: number) => void;
  onSelect: (selection: Selection | undefined) => void;
  onPickClip: (clipId: string | undefined) => void;
  onTogglePlay: () => void;
  /** Called when a clip was dragged to a new start (Move tool). Without it there is no Move tool. */
  onMoveClip?: (clipId: string, timelineStart: number) => void;
  grid?: BeatGrid | undefined;
  /** Stem groups derived from the project, which of them are folded, and the engine's rights view. */
  groups?: readonly StemGroup[];
  collapsed?: ReadonlySet<string>;
  onToggleGroup?: (groupId: string) => void;
  stems?: readonly Stem[];
}

const NO_GROUPS: readonly StemGroup[] = [];
const NONE: ReadonlySet<string> = new Set();
const LANE_HEIGHT = 84;
const LABEL_WIDTH = 100;
/** Snapping rounds a dragged clip's start to this many seconds. */
export const SNAP_SECONDS = 0.1;
export type Tool = "select" | "move";

export function Timeline({
  client,
  project,
  playhead,
  selection,
  selectedClipId,
  onPlayhead,
  onSelect,
  onPickClip,
  onTogglePlay,
  onMoveClip,
  grid,
  groups = NO_GROUPS,
  collapsed = NONE,
  onToggleGroup,
  stems = [],
}: Props) {
  const rate = project.sample_rate;
  const health = useMemo(() => healthMap(project, stems), [project, stems]);
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const total = Math.max(project.length_samples, rate);
  // Zoom is samples per pixel; viewStart is the first visible sample.
  const [spp, setSpp] = useState<number>();
  const [viewStart, setViewStart] = useState(0);
  const [tool, setTool] = useState<Tool>("select");
  const [snap, setSnap] = useState(true);

  useLayoutEffect(() => {
    const el = frame.current;
    if (!el) return;
    const measure = () => {
      setWidth(Math.max(100, Math.floor(el.clientWidth)));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => {
      observer.disconnect();
    };
  }, []);

  const fitSpp = Math.max(1, Math.ceil(total / width));
  const minSpp = 1;
  const scale = clamp(spp ?? fitSpp, minSpp, fitSpp);
  const visible = scale * width;
  const maxStart = Math.max(0, total - visible);
  const start = clamp(viewStart, 0, maxStart);

  const zoom = (factor: number, anchorSample = start + visible / 2) => {
    const next = clamp(Math.round(scale * factor), minSpp, fitSpp);
    const nextStart = clamp(
      Math.round(anchorSample - ((anchorSample - start) / scale) * next),
      0,
      Math.max(0, total - next * width),
    );
    setSpp(next);
    setViewStart(nextStart);
  };

  const toSample = (clientX: number, laneLeft: number) =>
    clamp(Math.round(start + (clientX - laneLeft) * scale), 0, total);
  const toX = (sample: number) => (sample - start) / scale;

  const onKeyDown = (event: KeyboardEvent) => {
    const step = (event.ctrlKey ? 10 : 1) * Math.max(1, Math.round(scale * 10));
    if (event.key === " ") {
      event.preventDefault();
      onTogglePlay();
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const next = clamp(playhead + (event.key === "ArrowLeft" ? -step : step), 0, total);
      if (event.shiftKey && selection) {
        const anchor = playhead === selection.start ? selection.end : selection.start;
        onSelect({
          trackId: selection.trackId,
          start: Math.min(anchor, next),
          end: Math.max(anchor, next),
        });
      }
      onPlayhead(next);
    } else if (event.key === "+" || event.key === "=") {
      zoom(0.5);
    } else if (event.key === "-") {
      zoom(2);
    } else if (event.key === "Escape") {
      onSelect(undefined);
    }
  };

  const renderTrack = (track: ProjectView["tracks"][number]) => {
    const clips = project.clips.filter((c) => c.track_id === track.id);
    return (
      <div className="timeline-row" key={track.id}>
        <div
          className={`lane-label${track.muted ? " muted-track" : ""}${track.solo ? " solo-track" : ""}`}
          style={{ width: LABEL_WIDTH }}
          data-testid={`track-label-${track.id}`}
          data-muted={track.muted}
          data-solo={track.solo}
        >
          {track.name}
          {track.muted && (
            <span className="lane-badge" title="Muted">
              M
            </span>
          )}
          {track.solo && (
            <span className="lane-badge solo" title="Solo">
              S
            </span>
          )}
        </div>
        <Lane
          width={width}
          clips={clips}
          trackId={track.id}
          client={client}
          project={project}
          health={health}
          start={start}
          scale={scale}
          selectedClipId={selectedClipId}
          selection={selection?.trackId === track.id ? selection : undefined}
          toSample={toSample}
          toX={toX}
          onPlayhead={onPlayhead}
          onSelect={onSelect}
          onPickClip={onPickClip}
          grid={grid}
          tool={onMoveClip ? tool : "select"}
          snapStep={snap ? Math.max(1, Math.round(SNAP_SECONDS * rate)) : 1}
          onMoveClip={onMoveClip}
        />
      </div>
    );
  };

  const ticks = buildTicks(start, visible, rate);

  return (
    <div className="timeline" data-testid="timeline">
      <div className="timeline-tools">
        <button
          type="button"
          onClick={() => {
            zoom(0.5);
          }}
          aria-label="Zoom in"
        >
          Zoom in
        </button>
        <button
          type="button"
          onClick={() => {
            zoom(2);
          }}
          aria-label="Zoom out"
        >
          Zoom out
        </button>
        <button
          type="button"
          onClick={() => {
            setSpp(undefined);
            setViewStart(0);
          }}
        >
          Fit
        </button>
        {onMoveClip && (
          <span className="tool-switch" role="group" aria-label="Pointer tool">
            <button
              type="button"
              className={tool === "select" ? "" : "secondary"}
              aria-pressed={tool === "select"}
              title="Click sets the playhead, drag on a clip selects a region"
              onClick={() => {
                setTool("select");
              }}
              data-testid="tool-select"
            >
              Select
            </button>
            <button
              type="button"
              className={tool === "move" ? "" : "secondary"}
              aria-pressed={tool === "move"}
              title="Drag a clip along its track. A clip cannot be dragged to another track yet."
              onClick={() => {
                setTool("move");
              }}
              data-testid="tool-move"
            >
              Move
            </button>
            <label className="check small">
              <input
                type="checkbox"
                checked={snap}
                onChange={(e) => {
                  setSnap(e.target.checked);
                }}
                data-testid="snap"
              />
              Snap {SNAP_SECONDS} s
            </label>
          </span>
        )}
        <span className="muted" data-testid="zoom-level">
          {scale === fitSpp ? "fit" : `${String(scale)} samples/px`}
        </span>
        <span className="muted spacer" aria-live="off">
          Playhead <strong data-testid="playhead-time">{formatPosition(playhead, rate)}</strong>
          {selection && (
            <>
              {" "}
              · Selection{" "}
              <strong data-testid="selection-range">
                {formatPosition(selection.start, rate)}–{formatPosition(selection.end, rate)}
              </strong>
            </>
          )}
        </span>
      </div>
      <div
        className="timeline-body"
        tabIndex={0}
        role="application"
        aria-label="Timeline. Arrow keys move the playhead, shift extends the selection, space plays, plus and minus zoom."
        onKeyDown={onKeyDown}
        data-testid="timeline-body"
      >
        <div className="timeline-row ruler-row">
          <div className="lane-label" style={{ width: LABEL_WIDTH }} />
          <div className="ruler" ref={frame} style={{ height: 22 }}>
            {ticks.map((tick) => (
              <span key={tick} className="tick" style={{ left: toX(tick) }}>
                {formatPosition(tick, rate)}
              </span>
            ))}
          </div>
        </div>
        {displayRows(project.tracks, groups).map((row) => {
          if (row.kind === "track") return renderTrack(row.track);
          const folded = collapsed.has(row.group.id);
          return (
            <div
              key={`group:${row.group.id}`}
              className="stem-group"
              data-testid="stem-group"
              data-group-id={row.group.id}
              data-collapsed={folded}
            >
              <GroupHeader
                group={row.group}
                folded={folded}
                project={project}
                client={client}
                stems={stems}
                health={health}
                selectedClipId={selectedClipId}
                start={start}
                scale={scale}
                width={width}
                toX={toX}
                onToggle={() => {
                  onToggleGroup?.(row.group.id);
                }}
              />
              {!folded && row.tracks.map(renderTrack)}
            </div>
          );
        })}
        <div
          className="playhead"
          style={{ left: LABEL_WIDTH + toX(playhead) }}
          aria-hidden="true"
        />
      </div>
      <input
        type="range"
        className="scroll"
        aria-label="Scroll timeline"
        min={0}
        max={maxStart}
        step={Math.max(1, Math.round(scale))}
        value={start}
        disabled={maxStart === 0}
        onChange={(e) => {
          setViewStart(Number(e.target.value));
        }}
      />
    </div>
  );
}

const OVERVIEW_HEIGHT = 28;

interface HeaderProps {
  group: StemGroup;
  folded: boolean;
  project: ProjectView;
  client: EngineClient;
  stems: readonly Stem[];
  health: ReadonlyMap<string, Health>;
  selectedClipId: string | undefined;
  start: number;
  scale: number;
  width: number;
  toX: (sample: number) => number;
  onToggle: () => void;
}

/**
 * The header of a stem group: a disclosure button, the run's label, the stem count, what the
 * engine says about the stems' rights, and, when folded, a compact overview of their waveforms.
 * Folding only hides lanes: tracks, clips, playback and export are not touched.
 */
function GroupHeader(props: HeaderProps) {
  const {
    group,
    folded,
    project,
    client,
    stems,
    health,
    selectedClipId,
    start,
    scale,
    width,
    toX,
  } = props;
  const note = licenseNote(group, project, stems);
  const clips = project.clips.filter((c) => group.clipIds.includes(c.id)).slice(0, 16);
  const count = group.trackIds.length;
  const problems = problemStems(group, project, health);
  const hiddenSelection =
    folded && selectedClipId !== undefined && group.clipIds.includes(selectedClipId);
  return (
    <div className="timeline-row group-header-row" data-testid="stem-group-header">
      <div className="lane-label group-toggle-cell" style={{ width: LABEL_WIDTH }}>
        <button
          type="button"
          className="group-toggle secondary"
          aria-expanded={!folded}
          aria-label={`${folded ? "Expand" : "Collapse"} stems: ${group.label}`}
          onClick={props.onToggle}
          // The timeline treats Space as play/pause; on this button it must only toggle.
          onKeyDown={(event) => {
            if (event.key === " " || event.key === "Enter") event.stopPropagation();
          }}
          data-testid="stem-group-toggle"
        >
          {folded ? "\u25B8" : "\u25BE"} Stems
        </button>
      </div>
      <div className="group-head" style={{ height: folded ? 34 + OVERVIEW_HEIGHT : 34 }}>
        <div className="group-title">
          <strong data-testid="stem-group-label">{group.label}</strong>
          <span className="muted small" data-testid="stem-group-count">
            {count} {count === 1 ? "stem" : "stems"}
          </span>
          {note.testDouble && <span className="badge warn">test double</span>}
          {note.localOnly && (
            <span
              className="badge info"
              title={note.reasons.join(" ")}
              data-testid="stem-group-local-only"
            >
              local use only
            </span>
          )}
          {problems.length > 0 && (
            <span className="badge bad" data-testid="stem-group-problems">
              {problems.length} of {count} {count === 1 ? "stem has" : "stems have"} a problem:{" "}
              {problems.map((p) => `${p.name}: ${describe(p.health)}`).join("; ")}
            </span>
          )}
          <span className="muted small" data-testid="stem-group-help">
            Edits apply to one stem at a time.
          </span>
          {hiddenSelection && (
            <span className="muted small">A stem in this group is selected.</span>
          )}
        </div>
        {folded && (
          <div
            className="group-overview"
            style={{ height: OVERVIEW_HEIGHT }}
            aria-hidden="true"
            data-testid="stem-group-overview"
          >
            {clips.map((clip) => (
              <ClipWave
                key={clip.id}
                clip={clip}
                client={client}
                project={project}
                health={health.get(clip.source_id)}
                x0={toX(clip.timeline_start)}
                x1={toX(clip.timeline_start + clip.duration)}
                start={start}
                scale={scale}
                width={width}
                selected={false}
                compact
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function buildTicks(start: number, visible: number, rate: number): number[] {
  const seconds = visible / rate;
  const steps = [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 300];
  const step = (steps.find((s) => seconds / s <= 8) ?? 600) * rate;
  const first = Math.ceil(start / step) * step;
  const out: number[] = [];
  for (let t = first; t < start + visible && out.length < 20; t += step) out.push(Math.round(t));
  return out;
}

interface LaneProps {
  width: number;
  clips: Clip[];
  trackId: string;
  client: EngineClient;
  project: ProjectView;
  health: ReadonlyMap<string, Health>;
  start: number;
  scale: number;
  selectedClipId: string | undefined;
  selection: Selection | undefined;
  toSample: (clientX: number, laneLeft: number) => number;
  toX: (sample: number) => number;
  onPlayhead: (sample: number) => void;
  onSelect: (selection: Selection | undefined) => void;
  onPickClip: (clipId: string | undefined) => void;
  grid: BeatGrid | undefined;
  tool: Tool;
  /** Dragged clips land on a multiple of this many samples (1 = no snapping). */
  snapStep: number;
  onMoveClip: ((clipId: string, timelineStart: number) => void) | undefined;
}

function Lane({
  width,
  clips,
  trackId,
  client,
  project,
  health,
  start,
  scale,
  selectedClipId,
  selection,
  toSample,
  toX,
  onPlayhead,
  onSelect,
  onPickClip,
  grid,
  tool,
  snapStep,
  onMoveClip,
}: LaneProps) {
  const ref = useRef<HTMLDivElement>(null);
  const drag = useRef<{ anchor: number; moved: boolean }>(undefined);
  // A clip being dragged with the Move tool: shown at its new place until the pointer is
  // released; only then is the engine asked to move it.
  const [moving, setMoving] = useState<{ clipId: string; from: number; to: number }>();

  const landing = (clip: Clip, anchor: number, sample: number) => {
    const raw = Math.max(0, clip.timeline_start + (sample - anchor));
    return Math.max(0, Math.round(raw / snapStep) * snapStep);
  };

  const clipAt = (sample: number) =>
    clips.find((c) => sample >= c.timeline_start && sample < c.timeline_start + c.duration);

  const onPointerDown = (event: React.PointerEvent) => {
    if (event.button !== 0) return;
    const left = ref.current?.getBoundingClientRect().left ?? 0;
    const sample = toSample(event.clientX, left);
    drag.current = { anchor: sample, moved: false };
    ref.current?.setPointerCapture(event.pointerId);
    if (tool === "move") {
      // The Move tool keeps the playhead and the selected clip when empty lane is clicked.
      const clip = clipAt(sample);
      if (clip) {
        onSelect(undefined);
        onPickClip(clip.id);
        setMoving({ clipId: clip.id, from: clip.timeline_start, to: clip.timeline_start });
      } else {
        onPlayhead(sample);
      }
      return;
    }
    onPlayhead(sample);
    onSelect(undefined);
    onPickClip(clipAt(sample)?.id);
  };

  const onPointerMove = (event: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const left = ref.current?.getBoundingClientRect().left ?? 0;
    const sample = toSample(event.clientX, left);
    if (!d.moved && Math.abs(sample - d.anchor) < 3 * scale) return;
    d.moved = true;
    if (tool === "move") {
      const held = clips.find((c) => c.id === moving?.clipId);
      if (held)
        setMoving({
          clipId: held.id,
          from: held.timeline_start,
          to: landing(held, d.anchor, sample),
        });
      return;
    }
    // A selection never leaves the clip it started in.
    const clip = clipAt(d.anchor);
    const low = clip ? clip.timeline_start : 0;
    const high = clip ? clip.timeline_start + clip.duration : 0;
    const a = clamp(Math.min(d.anchor, sample), low, high);
    const b = clamp(Math.max(d.anchor, sample), low, high);
    if (clip && b > a) onSelect({ trackId, start: a, end: b });
  };

  const onPointerUp = (event: React.PointerEvent) => {
    const d = drag.current;
    if (moving && d?.moved && event.type === "pointerup" && moving.to !== moving.from) {
      onMoveClip?.(moving.clipId, moving.to);
    }
    setMoving(undefined);
    drag.current = undefined;
    if (ref.current?.hasPointerCapture(event.pointerId)) {
      ref.current.releasePointerCapture(event.pointerId);
    }
  };

  return (
    <div
      className={tool === "move" ? "lane move-tool" : "lane"}
      ref={ref}
      style={{ height: LANE_HEIGHT }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      data-testid={`lane-${trackId}`}
    >
      {clips.map((clip) => (
        <ClipWave
          key={clip.id}
          clip={clip}
          client={client}
          project={project}
          health={health.get(clip.source_id)}
          x0={toX(clip.timeline_start)}
          x1={toX(clip.timeline_start + clip.duration)}
          start={start}
          scale={scale}
          width={width}
          selected={clip.id === selectedClipId}
          shift={moving?.clipId === clip.id ? (moving.to - moving.from) / scale : 0}
        />
      ))}
      {grid && <GridLines clips={clips} grid={grid} start={start} scale={scale} width={width} />}
      {selection && (
        <div
          className="selection"
          style={{
            left: toX(selection.start),
            width: Math.max(1, toX(selection.end) - toX(selection.start)),
          }}
          data-testid="selection"
        />
      )}
    </div>
  );
}

/** Effective beat grid of the analysed source, mapped through each clip onto the timeline. */
function GridLines(props: {
  clips: Clip[];
  grid: BeatGrid;
  start: number;
  scale: number;
  width: number;
}) {
  const { clips, grid, start, scale, width } = props;
  const lines: { x: number; down: boolean }[] = [];
  const downs = new Set(grid.downbeats);
  const spacing = grid.beats.length > 1 ? ((grid.beats[1] ?? 0) - (grid.beats[0] ?? 0)) / scale : 0;
  for (const clip of clips) {
    if (clip.source_id !== grid.sourceId) continue;
    for (const b of grid.beats) {
      if (b < clip.source_in || b >= clip.source_in + clip.duration) continue;
      const down = downs.has(b);
      if (!down && spacing < 5) continue;
      const x = (clip.timeline_start + (b - clip.source_in) - start) / scale;
      if (x >= 0 && x < width) lines.push({ x, down });
      if (lines.length > 4000) break;
    }
  }
  return (
    <div className="grid-lines" aria-hidden="true" data-testid="beat-grid">
      {lines.map((l) => (
        <span
          key={l.x}
          className={l.down ? "beat-line down" : "beat-line"}
          style={{ left: Math.round(l.x) }}
        />
      ))}
    </div>
  );
}

interface WaveProps {
  clip: Clip;
  client: EngineClient;
  project: ProjectView;
  /** What the engine says about this clip's audio; a problem draws a placeholder, not a waveform. */
  health: Health | undefined;
  x0: number;
  x1: number;
  start: number;
  scale: number;
  width: number;
  selected: boolean;
  /** A small overlay in a folded group header instead of a lane clip. */
  compact?: boolean;
  /** Pixels the clip is drawn away from its place while it is being dragged. */
  shift?: number;
}

/** The stems of a group that the engine reports as unusable, once per source. */
function problemStems(
  group: StemGroup,
  project: ProjectView,
  health: ReadonlyMap<string, Health>,
): { id: string; name: string; health: Health }[] {
  const ids = new Set(
    project.clips.filter((c) => group.clipIds.includes(c.id)).map((c) => c.source_id),
  );
  const out: { id: string; name: string; health: Health }[] = [];
  for (const source of project.sources) {
    const h = health.get(source.id);
    if (ids.has(source.id) && h && h.state !== "ok") {
      out.push({ id: source.id, name: source.original_name, health: h });
    }
  }
  return out;
}

function ClipWave({
  clip,
  client,
  project,
  health,
  x0,
  x1,
  start,
  scale,
  width,
  selected,
  compact = false,
  shift = 0,
}: WaveProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const unusable = health !== undefined && health.state !== "ok";

  // Only the visible part of the clip is requested, one min/max pair per pixel column.
  const visLeft = Math.max(0, Math.floor(x0));
  const visRight = Math.min(width, Math.ceil(x1));
  const columns = visRight - visLeft;
  const tStart = Math.max(clip.timeline_start, Math.floor(start + visLeft * scale));
  const tEnd = Math.min(
    clip.timeline_start + clip.duration,
    Math.max(tStart + 1, Math.ceil(start + visRight * scale)),
  );
  const srcStart = clip.source_in + (tStart - clip.timeline_start);
  const srcEnd = clip.source_in + (tEnd - clip.timeline_start);

  // Audio the engine already calls missing, damaged or rebuild-needed is not asked for.
  const loaded = usePeaks({
    client,
    projectId: project.id,
    revision: project.revision,
    sourceId: clip.source_id,
    start: srcStart,
    end: srcEnd,
    columns,
    enabled: !unusable,
  });
  // Peaks fetched while the audio was fine are not drawn once the engine calls it unusable.
  const peaks = unusable ? undefined : loaded.peaks;
  const failure = unusable ? undefined : loaded.failure;
  const key = loaded.key;

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const ctx = el.getContext("2d");
    if (!ctx) return;
    // Whatever was drawn for another range, clip or project is wiped first.
    ctx.clearRect(0, 0, el.width, el.height);
    if (!peaks) return;
    const css = getComputedStyle(el);
    ctx.fillStyle = css.getPropertyValue("--wave").trim() || "#5b4bdb";
    const channels = peaks.channels;
    const bandHeight = el.height / channels;
    for (let ch = 0; ch < channels; ch++) {
      const mins = peaks.min[ch] ?? [];
      const maxs = peaks.max[ch] ?? [];
      const mid = bandHeight * ch + bandHeight / 2;
      for (let x = 0; x < mins.length; x++) {
        const lo = ((mins[x] ?? 0) / peaks.scale) * (bandHeight / 2);
        const hi = ((maxs[x] ?? 0) / peaks.scale) * (bandHeight / 2);
        const top = mid - hi;
        ctx.fillRect(x, top, 1, Math.max(1, mid - lo - top));
      }
    }
  }, [peaks, key]);

  if (columns < 1) return null;
  const detail = unusable ? describe(health) : failure ? "Waveform unavailable" : undefined;
  const state = unusable ? health.state : failure ? "unavailable" : "ok";
  const name = project.sources.find((s) => s.id === clip.source_id)?.original_name ?? "audio";
  return (
    <div
      className={`clip${selected ? " selected" : ""}${compact ? " overview" : ""}${detail ? " problem" : ""}${shift !== 0 ? " dragging" : ""}`}
      style={{ left: x0 + shift, width: Math.max(1, x1 - x0) }}
      data-testid={compact ? "overview-clip" : "clip"}
      data-clip-id={clip.id}
      data-health={state}
      title={detail ? `${name}: ${failure ?? detail}` : undefined}
      {...(detail ? { role: "img", "aria-label": `${name}: ${failure ?? detail}` } : {})}
    >
      <canvas
        ref={canvas}
        width={columns}
        height={compact ? OVERVIEW_HEIGHT - 4 : LANE_HEIGHT - 8}
        style={{ position: "absolute", left: visLeft - x0, top: 4, width: columns }}
        aria-hidden="true"
      />
      {detail && (
        <span className="clip-problem" data-testid="clip-problem">
          {compact && health && health.state !== "ok" ? stateLabel(health.state) : detail}
        </span>
      )}
    </div>
  );
}
