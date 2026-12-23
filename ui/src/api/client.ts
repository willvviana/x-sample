import type { components } from "./schema";

export type SystemInfo = components["schemas"]["SystemInfo"];
export type BackendStatus = components["schemas"]["BackendStatus"];
export type ProbeRecord = components["schemas"]["ProbeRecord"];
export type Job = components["schemas"]["JobOut"];
export type BackendId = BackendStatus["id"];
export type ProjectView = components["schemas"]["ProjectView"];
export type ProjectList = components["schemas"]["ProjectList"];
export type Track = components["schemas"]["Track"];
export type Clip = components["schemas"]["Clip"];
export type RenderLevels = components["schemas"]["LevelsOut"];
export type AudioDevices = components["schemas"]["AudioDevices"];
export type AudioDevice = components["schemas"]["AudioDevice"];
export type Peaks = components["schemas"]["PeaksOut"];
export type ChannelMode = "keep" | "mono" | "stereo";
export type AnalysisView = components["schemas"]["AnalysisView"];
export type AnalysisResult = components["schemas"]["AnalysisResult"];
export type AnalysisCorrections = components["schemas"]["AnalysisCorrections"];
export type EffectiveAnalysis = components["schemas"]["EffectiveAnalysis"];
export type ChordOut = components["schemas"]["ChordOut"];
export type TagOut = components["schemas"]["TagOut"];
export type SeparationModelList = components["schemas"]["SeparationModelList"];
export type SeparationModel = components["schemas"]["SeparationModelOut"];
export type SeparationJob = components["schemas"]["SeparationJobOut"];
export type SeparateRequest = components["schemas"]["SeparateRequest"];
export type StemList = components["schemas"]["StemList"];
export type Stem = components["schemas"]["StemOut"];
export type ExportVerdict = components["schemas"]["ExportVerdict"];
export type ReleaseSheet = components["schemas"]["ReleaseSheet"];
export type ReleaseMetadata = components["schemas"]["ReleaseMetadata"];
export type AssistantPlan = components["schemas"]["Plan"];
export type AssistantStep = components["schemas"]["Step"];
export type AssistantReport = components["schemas"]["Report"];
export type AssistantPlanRequest = components["schemas"]["PlanRequest"];
export type AssistantCapabilities = components["schemas"]["Capabilities"];
export type AssistantAsk = components["schemas"]["AskOut"];
export type AssistantAskRequest = components["schemas"]["AskRequest"];
export type AssistantRun = components["schemas"]["RunStatus"];
export type ReferenceSummary = components["schemas"]["ReferenceSummary"];

/** The comparison sidecar (engine `audio/reference.py`, ADR-0031); measured, not judged. */
export interface ReferenceComparison {
  id: string;
  name: string;
  path: string;
  measured_at: string;
  comparison: {
    rows: {
      label: string;
      unit: string;
      mix: number | null;
      reference: number | null;
      difference: number | null;
    }[];
    suggestions: {
      id: string;
      kind: "export_master" | "track_gain" | "advice";
      text: string;
      track_id?: string;
      gain?: number;
      master_lufs?: number;
    }[];
    vocal_balance: {
      available: boolean;
      reason?: string;
      lead_minus_band_while_singing_lu?: { median: number | null };
    };
    playback_gain_db: number | null;
    needs_listening: string[];
  };
}
export type CompositionInfo = components["schemas"]["CompositionInfo"];
export type RevisionRequest = components["schemas"]["RevisionRequest"];
export type ArrangementRequest = components["schemas"]["ArrangementRequest"];
export type VocalRequest = components["schemas"]["VocalRequest"];
export type LyricsRequest = components["schemas"]["LyricsRequest"];
export type SongwritingOptions = components["schemas"]["SongwritingOptions"];
export type PlacementItem = components["schemas"]["PlacementItem"];
export type PlacementResult = components["schemas"]["PlacementResult"];
export type GenerationCapabilities = components["schemas"]["GenerationCapabilities"];
export type GenerationCapability = components["schemas"]["GenerationCapability"];
export type GenerationJob = components["schemas"]["GenerationJob"];
export type GenerationRequest = components["schemas"]["GenerationRequest"];
export type GenerationIntent = components["schemas"]["Intent"];
export type GenerationEstimate = components["schemas"]["Estimate"];
export type BriefReading = components["schemas"]["BriefOut"];
export type CompositionRequest = components["schemas"]["CompositionRequest"];

/** What made a take, as the engine wrote it next to the audio (generated/<id>/take.json). */
export interface Take {
  id: string;
  task: "music" | "instrument" | "vocals" | "transform" | "composition" | "composition_revision";
  /** For a change to one instrument of a composition in the project. */
  revision?: {
    action: "regenerate" | "replace" | "add";
    slug: string;
    new_slug: string | null;
    sections: number[];
  };
  engine: "acestep" | "arranger" | "composer";
  title: string;
  prompt: string;
  lyrics: string;
  instrument: string | null;
  vocal_kind: "lead" | "backing" | null;
  fidelity: number;
  fidelity_mapping?: string;
  seed: number;
  source_id: string | null;
  reference_source_id: string | null;
  device: string;
  created_at: string;
  accepted_at?: string;
  notes: string[];
  model: { name: string; kind: string; license: string };
  measurements: {
    duration_s: number;
    peak_dbfs: number | null;
    rms_dbfs: number | null;
    clipped_samples: number;
    silent_fraction: number;
  };
  similarity_to_source?: { loudness_contour: number; harmony: number } | null;
  timings: { wall_s: number; audio_s: number };
  /** A structured composition: what was written, and one entry per instrument track. */
  composition?: {
    bpm: number;
    key: string;
    meter: string;
    style: string;
    bars: number;
    sections: { name: string; role: string; start_s: number; end_s: number }[];
    loudness?: { integrated_lufs?: number | null; true_peak_dbtp?: number | null };
  };
  parts?: { slug: string; name: string; notes: number; gain_db: number }[];
  /** Sung vocals over a composition (ADR-0029): pitch and placement, not a listening verdict. */
  vocal_measurements?: {
    voiced_fraction: number;
    in_key_fraction?: number;
    median_abs_cents_from_semitone?: number;
    median_note?: string;
    sections: { section: string; lines: number; voiced_fraction: number }[];
  };
}

export interface Generations {
  takes: Take[];
  jobs: GenerationJob[];
}

// Same origin when the engine serves the built UI; the engine port during `vite` dev.
const ENGINE_URL: string =
  (import.meta.env.VITE_ENGINE_URL as string | undefined) ??
  (import.meta.env.DEV ? "http://127.0.0.1:8765" : "");

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export class EngineClient {
  constructor(private readonly token: string) {}

  private async raw(path: string, init: RequestInit = {}, contentType?: string): Promise<Response> {
    let response: Response;
    try {
      response = await fetch(`${ENGINE_URL}${path}`, {
        ...init,
        headers: {
          Authorization: `Bearer ${this.token}`,
          ...(contentType ? { "Content-Type": contentType } : {}),
        },
        credentials: "omit",
        cache: "no-store",
      });
    } catch {
      // A request the caller cancelled is not an engine failure.
      if (init.signal?.aborted) throw new DOMException("Request cancelled", "AbortError");
      throw new ApiError(0, "Engine unreachable");
    }
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = (await response.json()) as { detail?: unknown };
        if (typeof body.detail === "string") detail = body.detail;
      } catch {
        // keep statusText
      }
      throw new ApiError(response.status, detail);
    }
    return response;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await this.raw(path, init, init.body ? "application/json" : undefined);
    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  }

  private post<T>(path: string, body?: unknown): Promise<T> {
    return this.request(path, {
      method: "POST",
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    });
  }

  private patch<T>(path: string, body: unknown): Promise<T> {
    return this.request(path, { method: "PATCH", body: JSON.stringify(body) });
  }

  private del<T>(path: string): Promise<T> {
    return this.request(path, { method: "DELETE" });
  }

  private put<T>(path: string, body: unknown): Promise<T> {
    return this.request(path, { method: "PUT", body: JSON.stringify(body) });
  }

  // --- projects ---
  listProjects(): Promise<ProjectList> {
    return this.request("/api/projects");
  }
  currentProject(): Promise<ProjectView | null> {
    return this.request("/api/project");
  }
  createProject(name: string, sampleRate: number): Promise<ProjectView> {
    return this.post("/api/projects", { name, sample_rate: sampleRate });
  }
  openProject(path: string): Promise<ProjectView> {
    return this.post("/api/projects/open", { path });
  }
  renameProject(name: string): Promise<ProjectView> {
    return this.patch("/api/project", { name });
  }
  closeProject(): Promise<void> {
    return this.post("/api/project/close");
  }
  /** Restore the editable state before the last edit (sources and files are untouched). */
  undo(): Promise<ProjectView> {
    return this.post("/api/project/undo");
  }
  redo(): Promise<ProjectView> {
    return this.post("/api/project/redo");
  }
  /** Interpret a typed command against the open project. Read-only. */
  assistantPlan(body: AssistantPlanRequest): Promise<AssistantPlan> {
    return this.post("/api/assistant/plan", body);
  }
  /** Run planned steps as one edit; the report is read back from the project. */
  assistantRun(steps: AssistantStep[]): Promise<AssistantReport> {
    return this.post("/api/assistant/run", { steps });
  }
  assistantCapabilities(): Promise<AssistantCapabilities> {
    return this.request("/api/assistant");
  }
  /** Ask the local language model for a plan; poll `assistantAnswer` for it. */
  assistantAsk(body: AssistantAskRequest): Promise<AssistantAsk> {
    return this.post("/api/assistant/ask", body);
  }
  assistantAnswer(id: string): Promise<AssistantAsk> {
    return this.request(`/api/assistant/ask/${encodeURIComponent(id)}`);
  }
  /** Run a plan the user confirmed, without the steps at the `skip` indexes. */
  assistantExecute(planId: string, skip: number[]): Promise<AssistantRun> {
    return this.post("/api/assistant/execute", { plan_id: planId, skip });
  }
  assistantRunStatus(id: string): Promise<AssistantRun> {
    return this.request(`/api/assistant/runs/${encodeURIComponent(id)}`);
  }
  cancelAssistantRun(id: string): Promise<AssistantRun> {
    return this.post(`/api/assistant/runs/${encodeURIComponent(id)}/cancel`);
  }
  compositions(): Promise<CompositionInfo[]> {
    return this.request("/api/project/compositions");
  }
  singComposition(body: VocalRequest): Promise<GenerationJob> {
    return this.post("/api/project/compositions/vocals", body);
  }
  reviseComposition(body: RevisionRequest): Promise<GenerationJob> {
    return this.post("/api/project/compositions/revise", body);
  }
  arrangeComposition(body: ArrangementRequest): Promise<GenerationJob> {
    return this.post("/api/project/compositions/arrange", body);
  }
  saveProject(): Promise<ProjectView> {
    return this.post("/api/project/save");
  }
  verifyProject(): Promise<Job> {
    return this.post("/api/project/verify");
  }
  rebuildSource(id: string): Promise<Job> {
    return this.post(`/api/project/sources/${encodeURIComponent(id)}/rebuild`);
  }

  // --- analysis ---
  analysis(sourceId: string): Promise<AnalysisView> {
    return this.request(`/api/project/sources/${encodeURIComponent(sourceId)}/analysis`);
  }
  runAnalysis(sourceId: string, force = false): Promise<AnalysisView> {
    return this.post(`/api/project/sources/${encodeURIComponent(sourceId)}/analysis`, { force });
  }
  putCorrections(sourceId: string, body: AnalysisCorrections): Promise<AnalysisView> {
    return this.put(
      `/api/project/sources/${encodeURIComponent(sourceId)}/analysis/corrections`,
      body,
    );
  }
  resetCorrections(sourceId: string): Promise<AnalysisView> {
    return this.del(`/api/project/sources/${encodeURIComponent(sourceId)}/analysis/corrections`);
  }

  // --- editing ---
  addTrack(name?: string): Promise<ProjectView> {
    return this.post("/api/project/tracks", { name: name ?? null });
  }
  patchTrack(
    id: string,
    body: {
      name?: string;
      muted?: boolean;
      solo?: boolean;
      gain?: number;
      pan?: number;
      effects?: ProjectView["tracks"][number]["effects"];
    },
  ): Promise<ProjectView> {
    return this.patch(`/api/project/tracks/${encodeURIComponent(id)}`, body);
  }
  setMaster(gain: number): Promise<ProjectView> {
    return this.patch("/api/project/master", { gain });
  }
  /** Level and fades (in samples) of one clip. */
  mixClip(
    id: string,
    body: { gain?: number; fade_in?: number; fade_out?: number },
  ): Promise<ProjectView> {
    return this.patch(`/api/project/clips/${encodeURIComponent(id)}/mix`, body);
  }
  deleteTrack(id: string): Promise<ProjectView> {
    return this.del(`/api/project/tracks/${encodeURIComponent(id)}`);
  }
  // Clip edits apply to every clip linked to the clip (ADR-0023) unless `linked` is false.
  trimClip(id: string, start: number, end: number, linked = true): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/trim`, { start, end, linked });
  }
  resetTrim(id: string, linked = true): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/reset-trim`, { linked });
  }
  moveClip(
    id: string,
    timelineStart: number,
    linked = true,
    trackId?: string,
  ): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/move`, {
      timeline_start: timelineStart,
      linked,
      track_id: trackId ?? null,
    });
  }
  /** A copy of the clip; with `at` and `trackId`, a paste there. */
  duplicateClip(id: string, trackId?: string, at?: number): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/duplicate`, {
      track_id: trackId ?? null,
      at: at ?? null,
    });
  }
  crossfadeClip(id: string, length: number): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/crossfade`, { length });
  }
  moveTrack(id: string, index: number): Promise<ProjectView> {
    return this.post(`/api/project/tracks/${encodeURIComponent(id)}/move`, { index });
  }
  renderLevels(start: number, end: number): Promise<RenderLevels> {
    return this.request(`/api/project/render/levels?start=${String(start)}&end=${String(end)}`);
  }
  splitClip(id: string, at: number, linked = true): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/split`, { at, linked });
  }
  unlinkClips(id: string): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/unlink`);
  }
  linkClips(clipIds: string[]): Promise<ProjectView> {
    return this.post("/api/project/links", { clip_ids: clipIds });
  }
  deleteClip(id: string): Promise<ProjectView> {
    return this.del(`/api/project/clips/${encodeURIComponent(id)}`);
  }
  sliceClip(id: string, start: number, end: number, name?: string): Promise<ProjectView> {
    return this.post(`/api/project/clips/${encodeURIComponent(id)}/slice`, {
      start,
      end,
      name: name ?? null,
    });
  }
  renameSample(id: string, name: string): Promise<ProjectView> {
    return this.patch(`/api/project/samples/${encodeURIComponent(id)}`, { name });
  }
  deleteSample(id: string): Promise<ProjectView> {
    return this.del(`/api/project/samples/${encodeURIComponent(id)}`);
  }
  placeSample(id: string, trackId: string | null, at: number): Promise<ProjectView> {
    return this.post(`/api/project/samples/${encodeURIComponent(id)}/place`, {
      track_id: trackId,
      at,
    });
  }

  // --- audio ---
  searchNotes(query: string): Promise<string[]> {
    return this.post("/api/project/ecoa/notes/search", query);
  }
  songWindow(id: string, seconds: number) {
    return this.request<components["schemas"]["Window"] | null>(
      `/api/project/sources/${encodeURIComponent(id)}/song-window?seconds=${String(seconds)}`,
    );
  }
  transcribe(id: string, language: "en" | "pt"): Promise<Job> {
    return this.post(
      `/api/project/sources/${encodeURIComponent(id)}/transcribe?language=${language}`,
    );
  }
  jobStatus(id: string): Promise<Job> {
    return this.request(`/api/jobs/${encodeURIComponent(id)}`);
  }
  ecoaLibrary() {
    return this.request<components["schemas"]["Entry"][]>("/api/project/ecoa");
  }

  importEcoa(id: string, channels: ChannelMode) {
    return this.request<Job>(`/api/project/ecoa/${encodeURIComponent(id)}?channels=${channels}`, {
      method: "POST",
    });
  }

  async importFile(file: File, channels: ChannelMode): Promise<Job> {
    const query = new URLSearchParams({ filename: file.name, channels });
    const response = await this.raw(
      `/api/project/import?${query.toString()}`,
      { method: "POST", body: file },
      "application/octet-stream",
    );
    return (await response.json()) as Job;
  }
  peaks(
    sourceId: string,
    start: number,
    end: number,
    columns: number,
    signal?: AbortSignal,
  ): Promise<Peaks> {
    const q = new URLSearchParams({
      start: String(start),
      end: String(end),
      columns: String(columns),
    });
    return this.request(
      `/api/project/sources/${encodeURIComponent(sourceId)}/peaks?${q.toString()}`,
      signal ? { signal } : {},
    );
  }
  async renderMix(start: number, end: number, signal?: AbortSignal): Promise<ArrayBuffer> {
    return (await this.renderMixLevels(start, end, signal)).bytes;
  }
  /** The preview and what summing the audible tracks did to its level (engine headers). */
  async renderMixLevels(
    start: number,
    end: number,
    signal?: AbortSignal,
  ): Promise<{ bytes: ArrayBuffer; clippedSamples: number; peak: number }> {
    const q = new URLSearchParams({ start: String(start), end: String(end) });
    const init: RequestInit = signal ? { signal } : {};
    const response = await this.raw(`/api/project/render?${q.toString()}`, init);
    const bytes = await response.arrayBuffer();
    const clipped = Number(response.headers.get("X-Preview-Clipped-Samples"));
    const peak = Number(response.headers.get("X-Preview-Peak"));
    return {
      bytes,
      clippedSamples: Number.isFinite(clipped) ? clipped : 0,
      peak: Number.isFinite(peak) ? peak : 0,
    };
  }
  async renderSample(id: string): Promise<ArrayBuffer> {
    return (await this.raw(`/api/project/samples/${encodeURIComponent(id)}/render`)).arrayBuffer();
  }
  /** One source by itself, as imported: for auditioning it without placing it. */
  async renderSource(
    id: string,
    start: number,
    end: number,
    signal?: AbortSignal,
  ): Promise<ArrayBuffer> {
    const q = new URLSearchParams({ start: String(start), end: String(end) });
    const init: RequestInit = signal ? { signal } : {};
    return (
      await this.raw(`/api/project/sources/${encodeURIComponent(id)}/render?${q.toString()}`, init)
    ).arrayBuffer();
  }
  exportAudio(body: {
    kind: "sample" | "selection";
    sample_id?: string;
    start?: number;
    end?: number;
    name?: string;
    format?: "wav" | "flac" | "mp3";
    subtype?: "PCM_16" | "PCM_24" | "FLOAT" | "MP3_192" | "MP3_320";
    /** Master the export to this loudness (LUFS) under a -1 dBTP ceiling. */
    master_lufs?: number;
  }): Promise<Job> {
    return this.post("/api/project/exports", body);
  }
  // --- reference comparison (ADR-0031): the reference is only read, by its path ---
  addReference(path: string): Promise<Job> {
    return this.post("/api/project/references", { path });
  }
  listReferences(): Promise<ReferenceSummary[]> {
    return this.request("/api/project/references");
  }
  getReference(id: string): Promise<ReferenceComparison> {
    return this.request(`/api/project/references/${encodeURIComponent(id)}`);
  }
  deleteReference(id: string): Promise<void> {
    return this.del(`/api/project/references/${encodeURIComponent(id)}`);
  }
  async referenceAudio(id: string, startS: number, seconds: number): Promise<ArrayBuffer> {
    const q = new URLSearchParams({ start_s: String(startS), seconds: String(seconds) });
    return (
      await this.raw(`/api/project/references/${encodeURIComponent(id)}/audio?${q.toString()}`)
    ).arrayBuffer();
  }
  /** Write the release sheet (metadata and provenance) next to an export. Local only. */
  writeReleaseSheet(
    filename: string,
    body: Partial<ReleaseMetadata> & { title: string; artist: string },
  ): Promise<ReleaseSheet> {
    return this.post(`/api/project/exports/${encodeURIComponent(filename)}/release`, body);
  }
  async downloadExport(filename: string): Promise<void> {
    const blob = await (
      await this.raw(`/api/project/exports/${encodeURIComponent(filename)}`)
    ).blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 10_000);
  }

  // --- devices & recording ---
  audioDevices(): Promise<AudioDevices> {
    return this.request("/api/audio/devices");
  }
  refreshDevices(): Promise<Job> {
    return this.post("/api/audio/devices/refresh");
  }
  startRecording(device: AudioDevice, maxSeconds: number): Promise<Job> {
    return this.post("/api/audio/record", {
      device_index: device.index,
      device_name: device.name,
      kind: device.kind,
      max_seconds: maxSeconds,
    });
  }
  stopJob(id: string): Promise<Job> {
    return this.post(`/api/jobs/${encodeURIComponent(id)}/stop`);
  }

  system(): Promise<SystemInfo> {
    return this.request("/api/system");
  }

  detect(): Promise<Job> {
    return this.request("/api/backends/detect", { method: "POST" });
  }

  probes(): Promise<ProbeRecord[]> {
    return this.request("/api/probes");
  }

  runProbe(backend: BackendId, force = false): Promise<Job> {
    return this.request("/api/probes", {
      method: "POST",
      body: JSON.stringify({ backend, force }),
    });
  }

  // --- source separation (ADR-0021) and placement (ADR-0022) ---
  separationModels(): Promise<SeparationModelList> {
    return this.request("/api/separation/models");
  }
  startSeparation(sourceId: string, body: SeparateRequest): Promise<SeparationJob> {
    return this.post(`/api/project/sources/${encodeURIComponent(sourceId)}/separate`, body);
  }
  separationJob(jobId: string): Promise<SeparationJob> {
    return this.request(`/api/separation/jobs/${encodeURIComponent(jobId)}`);
  }
  stems(options: { sourceId?: string; verify?: boolean } = {}): Promise<StemList> {
    const q = new URLSearchParams();
    if (options.sourceId) q.set("source_id", options.sourceId);
    if (options.verify) q.set("verify", "true");
    const query = q.toString();
    return this.request(`/api/project/stems${query ? `?${query}` : ""}`);
  }
  /** Read-only: what an export would contain and whether model licenses block publishing. */
  exportVerdict(
    target:
      { kind: "selection"; start: number; end: number } | { kind: "sample"; sampleId: string },
  ): Promise<ExportVerdict> {
    const q = new URLSearchParams({ kind: target.kind });
    if (target.kind === "sample") q.set("sample_id", target.sampleId);
    else {
      q.set("start", String(target.start));
      q.set("end", String(target.end));
    }
    return this.request(`/api/project/export-verdict?${q.toString()}`);
  }
  removeStem(stemId: string): Promise<ProjectView> {
    return this.del(`/api/project/stems/${encodeURIComponent(stemId)}`);
  }
  placeSources(items: PlacementItem[], at = 0): Promise<PlacementResult> {
    return this.post("/api/project/placements", { at, items });
  }

  // --- generation (ADR-0025) ---
  generationCapabilities(): Promise<GenerationCapabilities> {
    return this.request("/api/generation/capabilities");
  }
  generationEstimate(
    task: GenerationRequest["task"],
    seconds: number,
    engine: "acestep" | "arranger",
  ): Promise<GenerationEstimate> {
    const q = new URLSearchParams({ task, seconds: String(seconds), engine });
    return this.request(`/api/generation/estimate?${q.toString()}`);
  }
  generations(): Promise<Generations> {
    return this.request<Generations>("/api/project/generations");
  }
  startGeneration(body: GenerationRequest): Promise<GenerationJob> {
    return this.post("/api/project/generations", body);
  }
  generationJob(id: string): Promise<GenerationJob> {
    return this.request(`/api/generation/jobs/${encodeURIComponent(id)}`);
  }
  cancelGeneration(id: string): Promise<GenerationJob> {
    return this.post(`/api/generation/jobs/${encodeURIComponent(id)}/cancel`);
  }
  async takeAudio(id: string, signal?: AbortSignal): Promise<ArrayBuffer> {
    const init: RequestInit = signal ? { signal } : {};
    return (
      await this.raw(`/api/project/generations/${encodeURIComponent(id)}/audio`, init)
    ).arrayBuffer();
  }
  /** Import the take as a source on its own track; returns the import job. */
  acceptTake(id: string, at?: number): Promise<Job> {
    return this.post(
      `/api/project/generations/${encodeURIComponent(id)}/accept`,
      at === undefined ? {} : { at },
    );
  }
  discardTake(id: string): Promise<void> {
    return this.del(`/api/project/generations/${encodeURIComponent(id)}`);
  }
  /** What the engine's keyword reader takes from a description, and the form it would get. */
  readBrief(text: string, signal?: AbortSignal): Promise<BriefReading> {
    return this.request("/api/generation/brief", {
      method: "POST",
      body: JSON.stringify({ text }),
      ...(signal ? { signal } : {}),
    });
  }
  startComposition(body: CompositionRequest): Promise<GenerationJob> {
    return this.post("/api/project/compositions", body);
  }
  writeLyrics(
    prompt: string,
    language = "en",
    direction?: Omit<LyricsRequest, "prompt" | "vocal_language" | "backend">,
  ): Promise<GenerationJob> {
    return this.post("/api/generation/lyrics", {
      prompt,
      vocal_language: language,
      ...(direction ?? {}),
    });
  }
  songwritingOptions(): Promise<SongwritingOptions> {
    return this.request("/api/generation/songwriting");
  }
  checkLyrics(text: string): Promise<components["schemas"]["Line"][]> {
    return this.post("/api/generation/prosody", { text });
  }
  saveLyrics(text: string): Promise<ProjectView> {
    return this.put("/api/project/lyrics", { text });
  }
  generationIntent(text: string): Promise<GenerationIntent> {
    return this.post("/api/assistant/intent", { text });
  }

  jobs(): Promise<Job[]> {
    return this.request("/api/jobs");
  }

  submitJob(kind: string, params: Record<string, unknown>): Promise<Job> {
    return this.request("/api/jobs", { method: "POST", body: JSON.stringify({ kind, params }) });
  }

  /** Cancels any job, a separation included (the engine keeps one cancel route). */
  cancelJob(id: string): Promise<Job> {
    return this.request(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
  }
}
