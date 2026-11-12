import { useCallback, useEffect, useMemo, useRef, useState, type SyntheticEvent } from "react";

import type { ChannelMode, EngineClient, Job, ProjectList } from "../api/client";
import { isActive } from "../jobs";
import { usePolling } from "../usePolling";
import { AnalysisPanel, type BeatGrid } from "./AnalysisPanel";
import { Recorder } from "./Recorder";
import { SamplesPanel } from "./SamplesPanel";
import { AssistantPanel } from "./AssistantPanel";
import { ExportVerdictNote } from "./ExportVerdictNote";
import { LinkBar } from "./LinkBar";
import { Timeline, type Selection } from "./Timeline";
import { SeparationPanel } from "../separation/SeparationPanel";
import { useSeparationModels, useSeparationPrefs } from "../separation/usePanel";
import { deriveGroups } from "../separation/groups";
import { useGroupCollapse, useProjectStems } from "../separation/useGroups";
import { useSeparation } from "../separation/useSeparation";
import { redactPaths } from "../separation/phase";
import { assessPlayback, describe, healthMap } from "./health";
import { usePlayable } from "./usePlayable";
import { useMixer } from "./useMixer";
import type { MixPatch } from "./mixer";
import { TrackList } from "./TracksPanel";
import { usePlayback } from "./playback";
import { previewWindow } from "./previewWindow";
import { stepLabel } from "./undoLabels";
import { clamp, formatDuration } from "./time";

interface Props {
  client: EngineClient;
  onUnauthorized: () => void;
}

const SAMPLE_RATES = [44100, 48000, 88200, 96000, 32000, 22050];
const PREVIEW_LIMIT_S = 120;
const AUDIO_KINDS = new Set([
  "import_audio",
  "export_audio",
  "record_audio",
  "verify_project",
  "analyze_audio",
]);

const KIND_LABEL: Record<string, string> = {
  import_audio: "Import",
  export_audio: "Export",
  record_audio: "Recording",
  verify_project: "Verify",
  analyze_audio: "Analysis",
};

export function Workspace({ client, onUnauthorized }: Props) {
  const loadProject = useCallback(() => client.currentProject(), [client]);
  const loadJobs = useCallback(() => client.jobs(), [client]);
  const projectPoll = usePolling(loadProject, 800);
  const jobsPoll = usePolling(loadJobs, 500);
  const [error, setError] = useState<string>();
  const [playhead, setPlayhead] = useState(0);
  const [selection, setSelection] = useState<Selection>();
  const [clipId, setClipId] = useState<string>();
  const [grid, setGrid] = useState<BeatGrid>();
  const playbackStart = useRef(0);
  // A preview covers at most PREVIEW_LIMIT_S. When a longer stretch was asked for, the window
  // that was played ends here, and the playhead moves there so Play continues with the next one.
  const windowEnd = useRef<number>(undefined);
  const playback = usePlayback(() => {
    if (windowEnd.current !== undefined) setPlayhead(windowEnd.current);
    windowEnd.current = undefined;
  });

  const serverProject = projectPoll.data ?? undefined;
  const mixer = useMixer(client, serverProject, projectPoll.refresh, (m) => {
    setError(m);
  });
  // Mixer edits the engine has not confirmed yet are laid over its project so controls, labels
  // and the playback assessment answer at once.
  const project = mixer.project;
  const jobs = useMemo(() => jobsPoll.data ?? [], [jobsPoll.data]);
  // Follows a separation of the open project to its real end (promotion included).
  const separation = useSeparation(client, project?.id, jobs, projectPoll.refresh);
  // The panel's models and choices live here so they survive closing and opening projects.
  const separationModels = useSeparationModels(client);
  const separationPrefs = useSeparationPrefs();
  // Stem groups are derived from the project; which are folded is a per-project browser setting.
  const groups = useMemo(() => (project ? deriveGroups(project) : []), [project]);
  const groupCollapse = useGroupCollapse(project?.id);
  const integrity = project?.sources.map((s) => `${s.id}:${s.status}`).join(",");
  const projectStems = useProjectStems(client, project?.id, project?.revision, integrity);

  const unauthorized = [projectPoll.error, jobsPoll.error].some((e) => e?.status === 401);
  useEffect(() => {
    if (unauthorized) onUnauthorized();
  }, [unauthorized, onUnauthorized]);

  // Drop selection state that no longer refers to anything after edits or project changes.
  useEffect(() => {
    if (!project) {
      setSelection(undefined);
      setClipId(undefined);
      setPlayhead(0);
      return;
    }
    if (clipId && !project.clips.some((c) => c.id === clipId)) setClipId(undefined);
    if (selection) {
      const clip = project.clips.find(
        (c) =>
          c.track_id === selection.trackId &&
          selection.start >= c.timeline_start &&
          selection.end <= c.timeline_start + c.duration,
      );
      if (!clip) setSelection(undefined);
    }
  }, [project, clipId, selection]);

  const report = useCallback((message: string) => {
    setError(message);
  }, []);

  const apply = useCallback(
    async (action: () => Promise<unknown>) => {
      setError(undefined);
      try {
        await action();
        projectPoll.refresh();
        jobsPoll.refresh();
      } catch (err) {
        report(err instanceof Error ? err.message : String(err));
      }
    },
    [projectPoll, jobsPoll, report],
  );

  const rate = project?.sample_rate ?? 48000;
  const total = project?.length_samples ?? 0;
  // The engine refuses to mix a missing or damaged source, or an original whose decoded media is
  // gone, when an audible clip uses it. Play is off then; a source that only lacks waveform data
  // does not stop playback. When the view cannot tell, the engine is asked once.
  const assessment = useMemo(
    () =>
      project
        ? assessPlayback(project, healthMap(project, projectStems))
        : { blocking: [], uncertain: [], rebuildOnly: [] },
    [project, projectStems],
  );
  const refusal = usePlayable(
    client,
    project?.id,
    project?.revision,
    integrity,
    total > 0 && assessment.uncertain.length > 0,
  );
  const unusable = useMemo(
    () => [
      ...assessment.blocking.map((u) => `${u.name}: ${redactPaths(describe(u.health))}`),
      ...(refusal ? assessment.uncertain.map((u) => `${u.name}: ${refusal}`) : []),
    ],
    [assessment, refusal],
  );
  const [together, setTogether] = useState(true);
  const activeClip = useMemo(() => {
    if (!project) return undefined;
    if (selection) {
      return project.clips.find(
        (c) =>
          c.track_id === selection.trackId &&
          selection.start >= c.timeline_start &&
          selection.end <= c.timeline_start + c.duration,
      );
    }
    return project.clips.find((c) => c.id === clipId);
  }, [project, selection, clipId]);

  // While the engine renders the preview, Play becomes "cancel": a second click, a move of the
  // playhead or leaving the project aborts the request, so a stale preview never starts.
  const [preparing, setPreparing] = useState(false);
  const renderAbort = useRef<AbortController>(undefined);
  const cancelPreparing = useCallback(() => {
    renderAbort.current?.abort();
    renderAbort.current = undefined;
    setPreparing(false);
  }, []);
  useEffect(() => cancelPreparing, [cancelPreparing]);

  // A preview is a snapshot of the mix. When the user changes the mix, a preview being prepared is
  // cancelled and playing audio is stopped (it no longer matches), and the page says so.
  const [mixNote, setMixNote] = useState<string>();
  const [clipNote, setClipNote] = useState<string>();
  const [limitNote, setLimitNote] = useState<string>();
  const changeMix = useCallback(
    (trackId: string, patch: MixPatch) => {
      const wasActive = playback.playing || renderAbort.current !== undefined;
      cancelPreparing();
      if (playback.playing) playback.stop();
      if (wasActive) setMixNote("The mix changed, so playback stopped. Press Play to hear it.");
      setClipNote(undefined);
      mixer.set(trackId, patch);
    },
    [playback, cancelPreparing, mixer],
  );

  const togglePlay = useCallback(() => {
    if (playback.playing) {
      playback.stop();
      return;
    }
    if (renderAbort.current) {
      cancelPreparing();
      return;
    }
    if (!project || total === 0 || unusable.length > 0) return;
    const limit = PREVIEW_LIMIT_S * rate;
    let start = selection ? selection.start : playhead >= total ? 0 : playhead;
    let end = selection ? selection.end : total;
    const wanted = end;
    end = Math.min(end, start + limit);
    start = clamp(start, 0, Math.max(0, end - 1));
    playbackStart.current = start;
    const window = previewWindow(
      start,
      end,
      wanted,
      rate,
      PREVIEW_LIMIT_S,
      selection !== undefined,
    );
    setLimitNote(window.note);
    windowEnd.current = window.continueAt;
    const controller = new AbortController();
    renderAbort.current = controller;
    setPreparing(true);
    setMixNote(undefined);
    setClipNote(undefined);
    // Wait until every mixer change has reached the engine, so the preview is of the current mix.
    mixer
      .idle()
      .then(() => {
        if (controller.signal.aborted) return undefined;
        return client.renderMixLevels(start, end, controller.signal);
      })
      .then((result) => {
        if (!result || controller.signal.aborted) return;
        renderAbort.current = undefined;
        setPreparing(false);
        if (result.clippedSamples > 0) {
          setClipNote(
            `This mix is too loud: ${String(result.clippedSamples)} samples are clipped (peak ${result.peak.toFixed(2)}, full scale is 1.00). Lower a track's gain.`,
          );
        }
        return playback.play(result.bytes);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        renderAbort.current = undefined;
        setPreparing(false);
        report(err instanceof Error ? err.message : String(err));
      });
  }, [
    client,
    playback,
    project,
    total,
    rate,
    selection,
    playhead,
    report,
    unusable,
    cancelPreparing,
    mixer,
  ]);

  // The playhead follows the audible position while playing.
  const livePlayhead =
    playback.playing && playback.elapsed !== null
      ? Math.round(playbackStart.current + playback.elapsed * rate)
      : playhead;

  const previewSample = (sampleId: string) => {
    windowEnd.current = undefined;
    setLimitNote(undefined);
    client
      .renderSample(sampleId)
      .then((bytes) => playback.play(bytes))
      .catch((err: unknown) => {
        report(err instanceof Error ? err.message : String(err));
      });
  };

  const audioJobs = jobs.filter((j) => AUDIO_KINDS.has(j.kind));
  const busy = audioJobs.some(isActive);

  // Until the first answer arrives we do not know whether a project is open. Showing the
  // chooser meanwhile offers actions on a state that is about to be replaced.
  if (projectPoll.data === undefined && projectPoll.error === undefined) {
    return (
      <div className="workspace" data-testid="workspace-loading" aria-busy="true">
        <p className="muted">Loading project…</p>
      </div>
    );
  }

  if (!project) {
    return (
      <ProjectStart
        client={client}
        busy={busy}
        error={error}
        onDone={() => {
          setError(undefined);
          projectPoll.refresh();
        }}
        onError={report}
      />
    );
  }

  return (
    <div className="workspace-shell">
      <div className="workspace" data-testid="workspace">
        <section className="panel full project-bar" aria-label="Project">
          <div>
            <h2 data-testid="project-name">{project.name}</h2>
            <p className="muted small">
              {project.sample_rate} Hz · {formatDuration(total, rate)} · {project.tracks.length}{" "}
              track(s) · revision {project.revision}
            </p>
          </div>
          <div className="row">
            <button type="button" onClick={() => void apply(() => client.saveProject())}>
              Save
            </button>
            <button
              type="button"
              className="secondary"
              onClick={() => void apply(() => client.verifyProject())}
            >
              Verify files
            </button>
            <button
              type="button"
              className="secondary"
              disabled={busy}
              onClick={() => {
                playback.stop();
                void apply(() => client.closeProject());
              }}
              data-testid="close-project"
            >
              Close project
            </button>
          </div>
        </section>

        {project.issues.length > 0 && (
          <div className="notice warn full" role="alert" data-testid="project-issues">
            {project.issues.map((issue) => (
              <p key={issue}>{issue}</p>
            ))}
            {project.sources
              .filter((s) => s.status === "needs_rebuild")
              .map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className="secondary"
                  onClick={() => void apply(() => client.rebuildSource(s.id))}
                >
                  Rebuild {s.original_name}
                </button>
              ))}
          </div>
        )}

        {error && (
          <div className="notice bad full" role="alert" data-testid="workspace-error">
            {error}
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setError(undefined);
              }}
            >
              Dismiss
            </button>
          </div>
        )}

        <section className="panel full" aria-labelledby="tl-title">
          <div className="panel-head">
            <h2 id="tl-title">Timeline</h2>
            <div className="row">
              <button
                type="button"
                onClick={togglePlay}
                disabled={total === 0 || (unusable.length > 0 && !playback.playing && !preparing)}
                data-testid="play"
                aria-pressed={playback.playing}
                aria-busy={preparing}
                aria-describedby={unusable.length > 0 ? "play-blocked" : undefined}
              >
                {playback.playing ? "Pause" : preparing ? "Preparing… (cancel)" : "Play"}
              </button>
              <button
                type="button"
                className="secondary"
                disabled={!project.undo.can_undo}
                onClick={() => {
                  setSelection(undefined);
                  void apply(() => client.undo());
                }}
                title={stepLabel("Undo", project.undo.undo_label)}
                data-testid="undo"
              >
                Undo
              </button>
              <button
                type="button"
                className="secondary"
                disabled={!project.undo.can_redo}
                onClick={() => {
                  setSelection(undefined);
                  void apply(() => client.redo());
                }}
                title={stepLabel("Redo", project.undo.redo_label)}
                data-testid="redo"
              >
                Redo
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  cancelPreparing();
                  playback.stop();
                  setPlayhead(0);
                }}
              >
                To start
              </button>
            </div>
          </div>
          {total === 0 ? (
            <p className="muted" data-testid="empty-timeline">
              This project has no audio yet. Import a file or record below.
            </p>
          ) : (
            <>
              {unusable.length > 0 && (
                <p
                  id="play-blocked"
                  className="notice bad"
                  role="status"
                  data-testid="play-blocked"
                >
                  Playback is unavailable because the timeline uses audio the engine cannot mix:{" "}
                  {unusable.join("; ")}. Mute or remove the clips that use it, or run the separation
                  again.
                </p>
              )}
              {mixNote && (
                <p className="notice" role="status" data-testid="mix-note">
                  {mixNote}
                </p>
              )}
              {limitNote && (
                <p className="notice" role="status" data-testid="preview-limit">
                  {limitNote}
                </p>
              )}
              {clipNote && (
                <p className="notice bad" role="status" data-testid="clip-warning">
                  {clipNote}
                </p>
              )}
              {assessment.rebuildOnly.length > 0 && (
                <p className="notice" role="status" data-testid="rebuild-note">
                  Waveform data must be rebuilt for{" "}
                  {assessment.rebuildOnly.map((u) => u.name).join(", ")}. Playback is not affected.
                </p>
              )}
              <Timeline
                client={client}
                project={project}
                playhead={livePlayhead}
                selection={selection}
                selectedClipId={activeClip?.id}
                onPlayhead={(s) => {
                  cancelPreparing();
                  if (playback.playing) playback.stop();
                  setPlayhead(s);
                }}
                onSelect={setSelection}
                onPickClip={setClipId}
                onTogglePlay={togglePlay}
                grid={grid}
                groups={groups}
                collapsed={groupCollapse.collapsed}
                onToggleGroup={groupCollapse.toggle}
                stems={projectStems}
              />
              {playback.error && <p className="notice bad">Playback failed: {playback.error}</p>}
              {selection && selection.end > selection.start && (
                <ExportVerdictNote
                  client={client}
                  target={{ kind: "selection", start: selection.start, end: selection.end }}
                  revision={project.revision}
                />
              )}
              <LinkBar
                clips={project.clips}
                clip={activeClip}
                playhead={playhead}
                together={together}
                onTogether={setTogether}
                onMove={() => {
                  if (activeClip)
                    void apply(() => client.moveClip(activeClip.id, playhead, together));
                }}
                onSplit={() => {
                  if (activeClip) {
                    void apply(() => client.splitClip(activeClip.id, playhead, together));
                    setSelection(undefined);
                  }
                }}
                onUnlink={() => {
                  if (activeClip) void apply(() => client.unlinkClips(activeClip.id));
                }}
                onLink={(ids) => {
                  void apply(() => client.linkClips(ids));
                }}
              />
              <EditBar
                disabled={busy}
                hasSelection={selection !== undefined}
                clipSelected={activeClip !== undefined}
                onTrim={() => {
                  if (activeClip && selection) {
                    void apply(() =>
                      client.trimClip(activeClip.id, selection.start, selection.end, together),
                    );
                    setSelection(undefined);
                  }
                }}
                onSlice={(name) => {
                  if (activeClip && selection) {
                    void apply(() =>
                      client.sliceClip(activeClip.id, selection.start, selection.end, name),
                    );
                  }
                }}
                onReset={() => {
                  if (activeClip) void apply(() => client.resetTrim(activeClip.id, together));
                }}
                onDelete={() => {
                  if (activeClip) void apply(() => client.deleteClip(activeClip.id));
                }}
                onExport={() => {
                  if (selection) {
                    void apply(() =>
                      client.exportAudio({
                        kind: "selection",
                        start: selection.start,
                        end: selection.end,
                        name: `${project.name} selection`,
                      }),
                    );
                  }
                }}
              />
            </>
          )}
        </section>

        <AnalysisPanel
          client={client}
          project={project}
          preferredSourceId={activeClip?.source_id}
          onGrid={setGrid}
          onError={report}
        />

        <TrackList
          client={client}
          project={project}
          apply={apply}
          onMix={changeMix}
          stems={projectStems}
        />

        <SamplesPanel
          client={client}
          project={project}
          playhead={playhead}
          onPreview={previewSample}
          onChanged={() => {
            projectPoll.refresh();
            jobsPoll.refresh();
          }}
          onError={report}
        />

        <AssistantPanel
          client={client}
          playhead={playhead}
          clipId={activeClip?.id}
          selection={selection}
          onChanged={projectPoll.refresh}
        />

        <ImportPanel client={client} disabled={false} apply={apply} />
        <Recorder client={client} jobs={jobs} onError={report} />

        <JobStrip jobs={audioJobs} client={client} />
      </div>
      <SeparationPanel
        key={project.id}
        client={client}
        project={project}
        models={separationModels}
        prefs={separationPrefs}
        controller={separation}
        stems={projectStems}
        playhead={livePlayhead}
        onPlaced={projectPoll.refresh}
      />
    </div>
  );
}

function EditBar(props: {
  disabled: boolean;
  hasSelection: boolean;
  clipSelected: boolean;
  onTrim: () => void;
  onSlice: (name: string | undefined) => void;
  onReset: () => void;
  onDelete: () => void;
  onExport: () => void;
}) {
  const [name, setName] = useState("");
  return (
    <div className="edit-bar row" role="toolbar" aria-label="Edit selection">
      <button
        type="button"
        onClick={props.onTrim}
        disabled={!props.hasSelection}
        data-testid="trim"
      >
        Trim clip to selection
      </button>
      <input
        aria-label="Sample name"
        placeholder="Sample name (optional)"
        value={name}
        maxLength={120}
        onChange={(e) => {
          setName(e.target.value);
        }}
      />
      <button
        type="button"
        onClick={() => {
          props.onSlice(name.trim() || undefined);
          setName("");
        }}
        disabled={!props.hasSelection}
        data-testid="slice"
      >
        Slice to sample
      </button>
      <button
        type="button"
        className="secondary"
        onClick={props.onExport}
        disabled={!props.hasSelection || props.disabled}
        data-testid="export-selection"
      >
        Export selection
      </button>
      <button
        type="button"
        className="secondary"
        onClick={props.onReset}
        disabled={!props.clipSelected}
        data-testid="reset-trim"
      >
        Reset trim
      </button>
      <button
        type="button"
        className="secondary"
        onClick={props.onDelete}
        disabled={!props.clipSelected}
      >
        Remove clip
      </button>
      <p className="small muted full">
        Drag on a clip to select a region. Trimming and slicing never change the original file.
      </p>
    </div>
  );
}

function ImportPanel({
  client,
  disabled,
  apply,
}: {
  client: EngineClient;
  disabled: boolean;
  apply: (action: () => Promise<unknown>) => Promise<void>;
}) {
  const [mode, setMode] = useState<ChannelMode>("keep");
  const input = useRef<HTMLInputElement>(null);
  return (
    <section className="panel" aria-labelledby="import-title" data-testid="import-panel">
      <div className="panel-head">
        <h2 id="import-title">Import audio</h2>
      </div>
      <p className="small muted">
        WAV, MP3, FLAC, OGG and M4A. The original file is kept untouched inside the project; a
        working copy is made at the project sample rate.
      </p>
      <label>
        Channels
        <select
          value={mode}
          onChange={(e) => {
            setMode(e.target.value as ChannelMode);
          }}
        >
          <option value="keep">Keep (mono stays mono, multichannel → stereo)</option>
          <option value="mono">Convert to mono</option>
          <option value="stereo">Convert to stereo</option>
        </select>
      </label>
      <label>
        Audio file
        <input
          ref={input}
          type="file"
          accept=".wav,.mp3,.flac,.ogg,.oga,.opus,.m4a,.aac,.aif,.aiff,audio/*"
          disabled={disabled}
          data-testid="import-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            void apply(() => client.importFile(file, mode)).finally(() => {
              if (input.current) input.current.value = "";
            });
          }}
        />
      </label>
    </section>
  );
}

function JobStrip({ jobs, client }: { jobs: Job[]; client: EngineClient }) {
  const recent = jobs.slice(0, 6);
  if (recent.length === 0) return null;
  return (
    <section className="panel full" aria-labelledby="jobs-strip-title" data-testid="job-strip">
      <h2 id="jobs-strip-title">Activity</h2>
      <ul className="activity">
        {recent.map((job) => (
          <li key={job.id} data-testid="activity-item" data-state={job.state}>
            <span className="kind">{KIND_LABEL[job.kind] ?? job.kind}</span>
            <span className={`state-${job.state}`}>{job.state}</span>
            {isActive(job) && job.kind !== "record_audio" && (
              <progress value={job.progress} max={1} aria-label={`${job.kind} progress`} />
            )}
            <span className="muted small">{job.error ?? job.message ?? ""}</span>
            {isActive(job) && job.kind !== "record_audio" && (
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  client.cancelJob(job.id).catch(() => undefined);
                }}
              >
                Cancel
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

function ProjectStart({
  client,
  busy,
  error,
  onDone,
  onError,
}: {
  client: EngineClient;
  busy: boolean;
  error: string | undefined;
  onDone: () => void;
  onError: (message: string) => void;
}) {
  const list = usePolling<ProjectList>(
    useCallback(() => client.listProjects(), [client]),
    4000,
  );
  const [name, setName] = useState("");
  const [rate, setRate] = useState(48000);
  const [working, setWorking] = useState(false);

  const act = async (action: () => Promise<unknown>) => {
    setWorking(true);
    try {
      await action();
      onDone();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  };

  const create = (event: SyntheticEvent) => {
    event.preventDefault();
    void act(() => client.createProject(name.trim(), rate));
  };

  return (
    <div className="workspace start" data-testid="project-start">
      <section className="panel" aria-labelledby="new-title">
        <h2 id="new-title">New project</h2>
        <form onSubmit={create} className="stack">
          <label>
            Name
            <input
              value={name}
              maxLength={120}
              required
              onChange={(e) => {
                setName(e.target.value);
              }}
              data-testid="project-name-input"
            />
          </label>
          <label>
            Sample rate
            <select
              value={rate}
              onChange={(e) => {
                setRate(Number(e.target.value));
              }}
              data-testid="project-rate"
            >
              {SAMPLE_RATES.map((r) => (
                <option key={r} value={r}>
                  {r} Hz
                </option>
              ))}
            </select>
          </label>
          <p className="small muted">
            Imported audio is converted to this rate for editing. Originals are never altered.
          </p>
          <button
            type="submit"
            disabled={working || busy || !name.trim()}
            data-testid="create-project"
          >
            Create project
          </button>
        </form>
        {list.data && (
          <p className="small muted">Projects are stored in {list.data.projects_dir}</p>
        )}
      </section>
      <section className="panel" aria-labelledby="open-title">
        <h2 id="open-title">Open project</h2>
        {list.data?.projects.length ? (
          <ul className="sample-list" data-testid="project-list">
            {list.data.projects.map((p) => (
              <li key={p.path}>
                <span>{p.name}</span>
                <span className="muted small">{p.path}</span>
                <button
                  type="button"
                  disabled={working}
                  onClick={() => void act(() => client.openProject(p.path))}
                >
                  Open
                </button>
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">No projects yet.</p>
        )}
      </section>
      {error && (
        <div className="notice bad full" role="alert" data-testid="workspace-error">
          {error}
        </div>
      )}
    </div>
  );
}
