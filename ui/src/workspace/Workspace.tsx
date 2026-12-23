import { useCallback, useEffect, useMemo, useRef, useState, type SyntheticEvent } from "react";

import type { EngineClient, Job, ProjectList, RenderLevels } from "../api/client";
import { CreatePage } from "../pages/CreatePage";
import { LibraryPage } from "../pages/LibraryPage";
import { SamplePage } from "../pages/SamplePage";
import type { StudioPage } from "../pages/pages";
import { isActive } from "../jobs";
import { usePolling } from "../usePolling";
import { AnalysisPanel, type BeatGrid } from "./AnalysisPanel";
import { ImportPanel } from "./ImportPanel";
import { ReferencePanel } from "./ReferencePanel";
import { Recorder } from "./Recorder";
import { SamplesPanel } from "./SamplesPanel";
import { AssistantPanel } from "./AssistantPanel";
import { ModelAssistant } from "./ModelAssistant";
import { CompositionPanel } from "./CompositionPanel";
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
import { ClipMixBar } from "./MixControls";
import { ArrangeBar } from "./ArrangeBar";
import { Meters } from "./Meters";
import { useMixer } from "./useMixer";
import type { MixPatch } from "./mixer";
import { TrackList } from "./TracksPanel";
import { AiStudio } from "../generation/AiStudio";
import { usePlayback } from "./playback";
import { previewWindow } from "./previewWindow";
import { stepLabel } from "./undoLabels";
import { clamp, formatDuration } from "./time";

interface Props {
  client: EngineClient;
  onUnauthorized: () => void;
  /** Which studio page is shown. The editor is the default and what a project opens into. */
  page?: StudioPage;
  onNavigate?: (page: StudioPage) => void;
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

const NOWHERE = (): void => undefined;

export function Workspace({
  client,
  onUnauthorized,
  page = "editor",
  onNavigate = NOWHERE,
}: Props) {
  const loadProject = useCallback(() => client.currentProject(), [client]);
  const loadJobs = useCallback(() => client.jobs(), [client]);
  const projectPoll = usePolling(loadProject, 800);
  const jobsPoll = usePolling(loadJobs, 500);
  const [error, setError] = useState<string>();
  // While the project is being closed its panels are unmounted, so none of their polls can ask
  // the engine about a project that is no longer open (the engine answers those with 409).
  const [closing, setClosing] = useState(false);
  const [playhead, setPlayhead] = useState(0);
  const [selection, setSelection] = useState<Selection>();
  const [clipId, setClipId] = useState<string>();
  const [grid, setGrid] = useState<BeatGrid>();
  const playbackStart = useRef(0);
  // Where Pause left off, so Play continues from there even inside a selection. Anything that
  // moves the playhead on purpose forgets it.
  const resumeAt = useRef<number>(undefined);
  // False while a sample (not the timeline mix) is being auditioned: pausing that only stops it.
  const mixPlaying = useRef(false);
  const [loop, setLoop] = useState(false);
  // A project opened from the Library: the editor is shown once this page has that project,
  // never with what is left of the one before.
  const [openedId, setOpenedId] = useState<string>();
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

  const arrivedId = projectPoll.data?.id;
  useEffect(() => {
    if (openedId === undefined || arrivedId !== openedId) return;
    setOpenedId(undefined);
    onNavigate("editor");
  }, [openedId, arrivedId, onNavigate]);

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
  const [exportFormat, setExportFormat] = useState<ExportFormat>("wav");
  const [targetLufs, setTargetLufs] = useState(-14);
  const [exportMaster, setExportMaster] = useState(false);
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
  // Copy and paste: the clip is copied by reference; paste duplicates it if it still exists.
  const [copied, setCopied] = useState<string>();
  const [levels, setLevels] = useState<RenderLevels>();
  const copiedClip = project?.clips.find((c) => c.id === copied);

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

  const stopPlayback = useCallback(() => {
    cancelPreparing();
    playback.stop();
    windowEnd.current = undefined;
    resumeAt.current = undefined;
  }, [cancelPreparing, playback]);

  // Leaving the editor page silences it: the other pages have no transport to stop it with.
  const leaving = page !== "editor";
  useEffect(() => {
    if (leaving) stopPlayback();
    // Only the page change matters; the callback's identity changes on every playback tick.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [leaving]);

  const togglePlay = useCallback(() => {
    if (playback.playing) {
      // Pause: the playhead stays where the sound stopped and Play continues from there.
      const at = mixPlaying.current
        ? clamp(Math.round(playbackStart.current + (playback.elapsed ?? 0) * rate), 0, total)
        : undefined;
      playback.stop();
      windowEnd.current = undefined;
      if (at !== undefined) {
        resumeAt.current = at;
        setPlayhead(at);
      }
      return;
    }
    if (renderAbort.current) {
      cancelPreparing();
      return;
    }
    if (!project || total === 0 || unusable.length > 0) return;
    const limit = PREVIEW_LIMIT_S * rate;
    const resume = resumeAt.current;
    resumeAt.current = undefined;
    const inside =
      selection !== undefined &&
      resume !== undefined &&
      resume > selection.start &&
      resume < selection.end;
    let start = selection ? (inside ? resume : selection.start) : playhead >= total ? 0 : playhead;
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
    windowEnd.current = loop ? undefined : window.continueAt;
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
        mixPlaying.current = true;
        setLevels(undefined);
        // The engine measured the levels while rendering; fetching them does not render again.
        client.renderLevels(start, end).then(setLevels, () => {
          setLevels(undefined);
        });
        return playback.play(result.bytes, { loop });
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
    loop,
  ]);

  // The playhead follows the audible position while playing.
  const livePlayhead =
    playback.playing && playback.elapsed !== null && mixPlaying.current
      ? Math.round(playbackStart.current + playback.elapsed * rate)
      : playhead;

  const previewSample = (sampleId: string) => {
    windowEnd.current = undefined;
    resumeAt.current = undefined;
    setLimitNote(undefined);
    client
      .renderSample(sampleId)
      .then((bytes) => {
        mixPlaying.current = false;
        return playback.play(bytes);
      })
      .catch((err: unknown) => {
        report(err instanceof Error ? err.message : String(err));
      });
  };

  const audioJobs = jobs.filter((j) => AUDIO_KINDS.has(j.kind));
  const busy = audioJobs.some(isActive);

  // Editor shortcuts. They never fire while typing, and Space, Delete, S and Home are left to
  // whatever control has the focus (a button, a slider, the timeline's own key handling).
  const onKey = useRef<(event: KeyboardEvent) => void>(undefined);
  useEffect(() => {
    onKey.current = (event) => {
      if (!project || page !== "editor" || event.defaultPrevented || event.altKey) return;
      const target = event.target instanceof HTMLElement ? event.target : null;
      const typing =
        target !== null &&
        (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      if (mod && key === "s") {
        event.preventDefault();
        void apply(() => client.saveProject());
        return;
      }
      if (typing) return;
      if (mod && key === "z" && !event.shiftKey) {
        event.preventDefault();
        if (!project.undo.can_undo) return;
        setSelection(undefined);
        void apply(() => client.undo());
        return;
      }
      if (mod && key === "c" && activeClip && window.getSelection()?.isCollapsed !== false) {
        setCopied(activeClip.id);
        return;
      }
      if (mod && key === "v" && copiedClip) {
        event.preventDefault();
        const trackId = activeClip?.track_id ?? copiedClip.track_id;
        void apply(() => client.duplicateClip(copiedClip.id, trackId, playhead));
        return;
      }
      if (mod && key === "d" && activeClip) {
        event.preventDefault();
        void apply(() => client.duplicateClip(activeClip.id));
        return;
      }
      if (mod && (key === "y" || (key === "z" && event.shiftKey))) {
        event.preventDefault();
        if (!project.undo.can_redo) return;
        setSelection(undefined);
        void apply(() => client.redo());
        return;
      }
      const onControl =
        target?.closest("button, a, summary, dialog, [role='slider'], [role='button']") != null;
      if (mod || onControl) return;
      if (event.key === " ") {
        event.preventDefault();
        togglePlay();
      } else if (key === "delete" && activeClip) {
        event.preventDefault();
        void apply(() => client.deleteClip(activeClip.id));
      } else if (key === "s" && activeClip) {
        const inside =
          playhead > activeClip.timeline_start &&
          playhead < activeClip.timeline_start + activeClip.duration;
        if (!inside) return;
        event.preventDefault();
        setSelection(undefined);
        void apply(() => client.splitClip(activeClip.id, playhead, together));
      } else if (key === "home") {
        event.preventDefault();
        stopPlayback();
        setPlayhead(0);
      }
    };
  });
  useEffect(() => {
    const listener = (event: KeyboardEvent) => onKey.current?.(event);
    window.addEventListener("keydown", listener);
    return () => {
      window.removeEventListener("keydown", listener);
    };
  }, []);

  // Closing ends when the engine reports no open project, or when closing failed.
  useEffect(() => {
    if (closing && (!project || error !== undefined)) setClosing(false);
  }, [closing, project, error]);

  // Until the first answer arrives we do not know whether a project is open. Showing the
  // chooser meanwhile offers actions on a state that is about to be replaced.
  if (closing || (projectPoll.data === undefined && projectPoll.error === undefined)) {
    return (
      <div className="workspace" data-testid="workspace-loading" aria-busy="true">
        <p className="muted">{closing ? "Closing project…" : "Loading project…"}</p>
      </div>
    );
  }

  if (page === "create") {
    return (
      <CreatePage
        client={client}
        project={project}
        onNavigate={onNavigate}
        onChanged={projectPoll.refresh}
      />
    );
  }

  if (page === "library") {
    return (
      <LibraryPage
        client={client}
        project={project}
        busy={busy}
        error={error}
        onError={report}
        onChanged={() => {
          setError(undefined);
          projectPoll.refresh();
        }}
        onNavigate={onNavigate}
        onOpened={setOpenedId}
      />
    );
  }

  if (!project) {
    return (
      <ProjectStart
        client={client}
        busy={busy}
        error={error}
        hint={
          page === "sample"
            ? "Samples live inside a project. Create or open one to import or record audio."
            : undefined
        }
        onDone={() => {
          setError(undefined);
          projectPoll.refresh();
        }}
        onError={report}
      />
    );
  }

  if (page === "sample") {
    return (
      <SamplePage
        client={client}
        project={project}
        jobs={jobs}
        activity={<JobStrip jobs={audioJobs} client={client} />}
        apply={apply}
        error={error}
        onError={report}
        onDismiss={() => {
          setError(undefined);
        }}
        onNavigate={onNavigate}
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
                setClosing(true);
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
                  stopPlayback();
                  setPlayhead(0);
                }}
              >
                To start
              </button>
              <button
                type="button"
                className="secondary"
                disabled={!playback.playing && !preparing}
                onClick={stopPlayback}
                title="Stop and go back to where playback started"
                data-testid="stop"
              >
                Stop
              </button>
              <button
                type="button"
                className={loop ? "" : "secondary"}
                aria-pressed={loop}
                disabled={playback.playing || preparing}
                onClick={() => {
                  setLoop((on) => !on);
                }}
                title="Repeat the selection, or the whole preview when nothing is selected"
                data-testid="loop"
              >
                Loop
              </button>
              <label className="check small volume">
                Volume
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={Math.round(playback.volume * 100)}
                  aria-label="Listening volume (does not change the project or exports)"
                  onChange={(e) => {
                    playback.setVolume(Number(e.target.value) / 100);
                  }}
                  data-testid="monitor-volume"
                />
              </label>
              <select
                aria-label="Format of the exported mix"
                value={exportFormat}
                onChange={(e) => {
                  setExportFormat(e.target.value as ExportFormat);
                }}
                data-testid="export-format"
              >
                <option value="wav">WAV 24-bit</option>
                <option value="flac">FLAC 24-bit</option>
                <option value="mp3">MP3 320 kbit/s</option>
              </select>
              <label
                className="check small"
                title="Aims for the selected loudness and keeps true peaks under -1 dBTP with a limiter when needed. The project is not changed."
              >
                <input
                  type="checkbox"
                  checked={exportMaster}
                  onChange={(e) => {
                    setExportMaster(e.target.checked);
                  }}
                  data-testid="export-master"
                />
                Master export
              </label>
              {exportMaster && (
                <label>
                  Target loudness
                  <select
                    value={targetLufs}
                    onChange={(e) => {
                      setTargetLufs(Number(e.target.value));
                    }}
                  >
                    {[-12, -14, -16, -18, -23].map((value) => (
                      <option key={value} value={value}>
                        {value} LUFS
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <button
                type="button"
                className="secondary"
                disabled={total === 0 || busy}
                onClick={() => {
                  void apply(() =>
                    client.exportAudio({
                      kind: "selection",
                      start: 0,
                      end: total,
                      name: `${project.name} ${exportMaster ? "master" : "mix"}`,
                      format: exportFormat,
                      subtype: exportFormat === "mp3" ? "MP3_320" : "PCM_24",
                      ...(exportMaster ? { master_lufs: targetLufs } : {}),
                    }),
                  );
                }}
                title="Export the whole timeline. It appears under Samples, in Exports, with its measured loudness."
                data-testid="export-mix"
              >
                Export mix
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
                  resumeAt.current = undefined;
                  setPlayhead(s);
                }}
                onMoveClip={(id, at) => {
                  void apply(() => client.moveClip(id, at, together));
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
              <ClipMixBar
                clip={activeClip}
                rate={project.sample_rate}
                disabled={busy}
                onChange={(body) => {
                  if (!activeClip) return;
                  if (playback.playing) playback.stop();
                  void apply(() => client.mixClip(activeClip.id, body));
                }}
              />
              {playback.playing && mixPlaying.current && (
                <Meters
                  levels={levels}
                  tracks={project.tracks}
                  rate={project.sample_rate}
                  elapsed={playback.elapsed}
                />
              )}
              <ArrangeBar
                clip={activeClip}
                tracks={project.tracks}
                rate={project.sample_rate}
                playhead={playhead}
                copied={copiedClip}
                disabled={busy}
                onCopy={() => {
                  if (activeClip) setCopied(activeClip.id);
                }}
                onDuplicate={() => {
                  if (activeClip) void apply(() => client.duplicateClip(activeClip.id));
                }}
                onPaste={(trackId) => {
                  if (copiedClip)
                    void apply(() => client.duplicateClip(copiedClip.id, trackId, playhead));
                }}
                onMoveToTrack={(trackId) => {
                  if (activeClip)
                    void apply(() =>
                      client.moveClip(activeClip.id, activeClip.timeline_start, together, trackId),
                    );
                }}
                onCrossfade={(samples) => {
                  if (activeClip) void apply(() => client.crossfadeClip(activeClip.id, samples));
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

        <AiStudio
          key={project.id}
          client={client}
          project={project}
          preferredSourceId={activeClip?.source_id}
          onChanged={projectPoll.refresh}
          onError={report}
        />

        <CompositionPanel client={client} project={project} onError={report} />

        <ReferencePanel
          key={`ref-${project.id}`}
          client={client}
          project={project}
          jobs={jobs}
          onChanged={projectPoll.refresh}
          onError={report}
        />

        <ModelAssistant
          client={client}
          playhead={playhead}
          selection={selection}
          onChanged={projectPoll.refresh}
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

type ExportFormat = "wav" | "flac" | "mp3";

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
        Drag on a clip to select a region; with the Move tool, drag a clip along its track. Trimming
        and slicing never change the original file. Shortcuts: Space play/pause, S split at the
        playhead, Delete remove clip, Ctrl+C copy, Ctrl+V paste at the playhead, Ctrl+D duplicate,
        Home to start, Ctrl+Z undo, Ctrl+Y redo, Ctrl+S save.
      </p>
    </div>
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
  hint,
  onDone,
  onError,
}: {
  client: EngineClient;
  busy: boolean;
  error: string | undefined;
  hint?: string | undefined;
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
      {hint && (
        <p className="notice info full" data-testid="start-hint">
          {hint}
        </p>
      )}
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
