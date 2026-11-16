# Architectural Decisions

Lightweight ADRs. Status values: **Proposed** (awaiting user approval), **Accepted**, **Superseded by ADR-XXXX**, **Rejected**.

Template:

```
## ADR-XXXX — Title
- Status:
- Date:
- Context:
- Decision:
- Consequences:
- Risks:
- Alternatives considered:
```

---

## ADR-0001 — Local-first with explicit opt-in for external services
- Status: Accepted (from project brief)
- Date: 2026-10-28
- Context: The project edits users' private audio and voices. The development environment also exposes external MCP services (e.g. a cloud music generator).
- Decision: All processing runs locally by default. No audio, lyrics or metadata is sent anywhere without explicit, per-action approval. The engine binds to 127.0.0.1. Model downloads are approval-gated and recorded with license and hash.
- Consequences: Feature quality is bounded by models that run on 8 GB VRAM / 16 GB RAM. Cloud features, if ever added, live in a separate, clearly labelled module.
- Alternatives considered: Hybrid cloud inference by default — rejected for privacy.

## ADR-0002 — Python engine + web UI over an authenticated localhost API
- Status: Accepted
- Date: 2026-10-28
- Context: The AI audio ecosystem is Python-centric. The UI needs a waveform/timeline editor and must be testable with Playwright. A server on 127.0.0.1 is still reachable by every local process and by any web page open in the user's browser (cross-site requests, DNS rebinding).
- Decision: Python package `xsample` (FastAPI + uvicorn) owns state, DSP and orchestration. TypeScript/React/Vite UI talks to it over HTTP. The API requires a per-launch bearer token and enforces Host and Origin validation (ADR-0008). The built UI is served by the engine on the same origin with a strict CSP; during development the Vite server is an explicitly allowed origin. Phase 0 delivers job updates by authenticated HTTP polling; a WebSocket channel may be added later with the same token/Origin rules.
- Consequences: Clear separation; the UI is testable in a browser and the engine headless. Two toolchains. The API passes file references and metadata, never bulk audio as JSON. Where real-time playback lives (engine vs Web Audio) is decided before Phase 8.
- Risks: Browser memory limits for long multitrack sessions (mitigated by streaming peaks/previews from the engine); token handling in the browser (kept in sessionStorage, delivered via URL fragment).
- Alternatives considered: Qt/PySide6 desktop app; Electron with Node-native audio; DAW plugin only.

## ADR-0003 — Modular inference adapters: DirectML, Vulkan, CPU
- Status: Accepted
- Date: 2026-10-28
- Context: Reference GPU is an AMD RX 5700 XT (RDNA1, gfx1010, 8 GB). CUDA is unavailable; ROCm/HIP on Windows does not officially support gfx1010. DirectML runs on DirectX 12 GPUs but its ONNX Runtime package lags upstream (1.24.x vs 1.31.x) and not every operator runs on it. There is no general-purpose Python Vulkan inference runtime; Vulkan acceleration comes from specific native runners (e.g. ggml/whisper.cpp builds).
- Decision:
  - `runtime/` exposes backend adapters: **CPU** (ONNX Runtime CPU EP — mandatory reference), **DirectML** (ONNX Runtime DirectML EP), **Vulkan** (native runner executables, model-specific).
  - **No model is assumed to support any backend.** Each model declares candidate backends; before first use on a machine the backend is **probed** with a known input and compared to the CPU/NumPy reference. Results (pass/fail, error, timing, memory) are cached keyed by model hash, backend, adapter, driver version and runtime version, and re-probed when any of these change.
  - Strict GPU runs disable CPU-EP fallback; non-strict runs report which nodes fell back.
  - Vulkan detection reports driver/device presence only and claims no model support until a specific runner is approved and probed.
  - PyTorch-only models may get an optional per-model adapter (CPU, or torch-directml if it passes probes), never a global assumption.
- Consequences: Conversion and parity work per model. Some models will be CPU-only. Switching to Windows ML or a future ROCm path is contained to new adapters.
- Risks: DirectML maintenance pace; operator gaps; driver-specific numerical differences.
- Alternatives considered: torch-directml as the main path; ROCm on Windows/WSL2 (unsupported for RDNA1); CPU only.

## ADR-0004 — Python 3.12 with locked dependencies
- Status: Accepted (supersedes the earlier 3.11 proposal)
- Date: 2026-10-28
- Context: Current numpy (2.5) and scipy (1.18) no longer publish Python 3.11 wheels. onnxruntime-directml publishes cp311–cp314 wheels. The machine default is 3.14, which some ML packages may lag.
- Decision: The engine targets Python 3.12 (`requires-python = ">=3.12,<3.13"`), managed by uv with a committed `uv.lock`. Dependencies use bounded ranges at known-stable versions, not automatic newest releases. The UI uses `package-lock.json` with versions chosen for mutual peer compatibility (e.g. TypeScript 5.9 because typescript-eslint and openapi-typescript do not yet support 6+/7).
- Consequences: Reproducible installs; the Store `python` stub is never used.
- Alternatives considered: 3.11 (losing current numpy/scipy); 3.14 (wheel availability risk); conda.

## ADR-0005 — Resource budgets, isolated workers, explicit unloading
- Status: Accepted
- Date: 2026-10-28
- Context: 8 GB VRAM (~0.5–1 GB used by the desktop; no integrated GPU) and 16 GB RAM are shared with the OS, browser and other apps. Unloading a model inside a long-lived process does not reliably return GPU memory.
- Decision:
  - All inference runs in **worker processes** (ADR-0007); a worker exits after its job, which is the explicit and reliable unload. Inside a worker, sessions are released before exit.
  - The engine enforces a configurable **VRAM budget** (default 6.5 GiB) and a **per-worker RAM limit** via a Windows Job Object. GPU jobs run one at a time.
  - Jobs declare estimated memory; the engine rejects jobs that exceed budgets instead of attempting them.
  - Long audio is processed in bounded chunks whose size is chosen from **measured** per-chunk timings (no fixed driver-timeout assumption).
  - Every job reports backend, adapter, wall time, peak worker RAM and (where Windows counters allow) dedicated GPU memory.
- Consequences: Process start-up and model load cost per job (acceptable for batch operations; a persistent per-model worker may be added later with the same isolation).
- Risks: GPU memory counters are approximate; Job Object limits apply after process start.
- Alternatives considered: Keeping all models resident (does not fit); in-process inference (unload and crash isolation problems).

## ADR-0006 — Non-destructive project storage with a sample-accurate time base
- Status: Accepted
- Date: 2026-10-28
- Context: AI edits are expensive and must be comparable (A/B, fidelity control) and reversible. Lyrics sync, vocal replacement and multitrack editing need positions that survive edits such as trimming and time-stretching.
- Decision:
  - A project is a folder: `project.json` (tracks, clips, operation graph, metadata), `sources/` (immutable originals, content-addressed by SHA-256), `analysis/` (binary sidecars such as `.npy` for pitch, beats, alignments), `cache/` (re-creatable renders and stems).
  - **Positions are integer sample counts** at a declared sample rate; no floating-point seconds in stored data.
  - Each clip has a **source-to-timeline time map** (piecewise-linear anchors) so lyric/word timings and analysis attached to source audio can be projected onto the timeline after edits.
  - Every derived artefact records **versioned processing metadata**: operation id, input hashes, model id + hash, backend, parameters, engine version. Cache entries are keyed by this metadata.
- Consequences: Cheap undo/redo and re-render; deterministic invalidation. Disk usage grows; cache cleanup required. Implementation starts in Phase 1.
- Alternatives considered: SQLite project database (possible later); destructive edits (rejected); float-second positions (rejected — drift and rounding).

## ADR-0007 — Worker isolation, cancellation and crash recovery
- Status: Accepted
- Date: 2026-10-28
- Context: GPU drivers, native libraries and models can crash, hang, leak or exhaust memory. Conflicting dependencies between future models may need separate environments.
- Decision:
  - Each job runs in a separate process (`python -m xsample.workers.main`), started with an explicit job specification on stdin.
  - Protocol: newline-delimited JSON on a dedicated stdout channel (`progress`, `result`, `error`, `cancelled`); library output is redirected to stderr, whose tail is kept for diagnostics.
  - Each worker is placed in a Windows **Job Object** with a memory limit and `KILL_ON_JOB_CLOSE`, so workers cannot outlive the engine.
  - **Cancellation** is cooperative first (`cancel` message on stdin, checked between chunks), then forced termination after a grace period.
  - **Crash recovery:** a worker exit without a result marks the job `failed` with exit code and stderr tail; the engine stays up and the next job starts a fresh worker. Wall-clock timeouts terminate stuck workers.
  - Workers inherit network blocking when the engine runs offline/tests.
  - Job history is in-memory in Phase 0; persistence comes with the project format.
- Consequences: Robustness and reliable memory release at the cost of per-job start-up time (~1 s).
- Alternatives considered: Threads (no crash isolation); multiprocessing pools (harder to kill and limit cleanly on Windows).

## ADR-0008 — Local API authentication, origin validation and security boundaries
- Status: Accepted
- Date: 2026-10-28
- Context: Binding to 127.0.0.1 does not stop a malicious web page from sending requests to the engine, nor DNS-rebinding attacks.
- Decision:
  - **Token:** a random per-launch token (≥256 bits) required as `Authorization: Bearer` on every `/api` route except `/api/health`. Compared in constant time. Delivered to the browser via the launch URL fragment (`#token=…`, never sent to servers), then kept in `sessionStorage`.
  - **Host validation:** only `127.0.0.1:<port>` and `localhost:<port>` (blocks DNS rebinding).
  - **Origin validation:** requests carrying an `Origin` must match the allow-list (engine origin, dev UI origin); `null` and unknown origins get 403 — including CORS preflights. Requests without `Origin` but with `Sec-Fetch-Site: cross-site|same-site` are rejected. Requests with neither header are treated as non-browser clients and still need the token.
  - **CORS:** only allow-listed origins, no credentials/cookies, limited methods and headers.
  - **Headers:** `nosniff`, `no-referrer`, `no-store` for API responses; strict CSP and `frame-ancestors 'none'` for the served UI.
  - **Limits:** request body size cap; job kinds are an allow-list; test-only job kinds are disabled unless explicitly enabled.
  - **Boundary:** the engine trusts the same Windows user (who could read the token from process memory or environment). It does not defend against malware running as that user.
- Consequences: Phase 0 API docs (`/docs`) are disabled by default; the OpenAPI schema is exported offline for UI type generation.
- Alternatives considered: Cookies (CSRF exposure); no auth on loopback (unsafe); OS named pipes (not browser-reachable).

## ADR-0009 — Audio pipeline and project storage details (Phase 1)
- Status: Accepted (refines ADR-0006)
- Date: 2026-10-28
- Context: ADR-0006 fixed the non-destructive principle; Phase 1 needed concrete formats, an import path and a playback strategy.
- Decision:
  - **Project folder:** `project.json` (strict pydantic schema, `format_version`, integrity validation on load, atomic save with `.bak` and backup recovery), `sources/<sha256>.<ext>` (read-only originals, content-addressed, duplicates reuse the same file), `cache/media/` (float32 WAV working copy at the project sample rate), `analysis/peaks/*.npz` (peak pyramid), `cache/{incoming,recording,tmp}`, `exports/`. A `.xsample.lock` file (pid + process start time) prevents two engines opening one project; stale locks are taken over.
  - **Project sample rate** is chosen at creation (22.05–96 kHz, default 48 kHz). Imports are resampled by FFmpeg to it; mono/stereo conversion is explicit (`keep` / `mono` / `stereo`). All positions are integer samples at that rate.
  - **Decoding:** FFmpeg (pipe, float32, 65 536-frame chunks) decodes every format; libsndfile writes/reads WAV and FLAC. Memory is bounded by the chunk size, not by duration.
  - **Edits** are operations on the manifest (`trim`, `slice` into *samples*, `move`, `delete`, tracks). Each edit is applied to a copy, validated, saved, then swapped in. Clips carry source-to-timeline anchor pairs; only unity maps are accepted in Phase 1, the helpers are general for later stretch.
  - **Waveforms:** int16 min/max pyramid (base block 64 frames, factor 4); the API returns exact per-column extrema for any visible range and falls back to raw reads when zoomed below the base block.
  - **Playback:** the engine renders a 16-bit WAV preview (max 120 s) of the requested range; the UI plays it with Web Audio. The UI mixes nothing. A real-time engine-side mixer remains the Phase 8 decision.
  - **Export:** a worker job renders from a server-built render plan to `exports/` (WAV 16/24/float, FLAC 16/24), never overwriting an existing file; results are downloaded through the API.
  - **Import upload:** the browser streams the file body to `cache/incoming/` (size-capped, extension allow-list); a worker job then hashes, stores the original, decodes and builds peaks. Failure or cancellation removes every partial file.
- Consequences: Edits cost milliseconds (manifest only). Disk use is about 1 original + 1 float32 working copy per source. Long previews are capped.
- Risks: Float32 working copies are large (about 1 GB/hour stereo at 48 kHz); a cleanup/rebuild policy is a later concern.
- Alternatives considered: Decode on the fly from originals (slow scrubbing, lossy-codec seeking); in-memory audio in the API process (violates worker isolation).

## ADR-0010 — Audio capture with PyAudioWPatch (WASAPI) in an isolated worker
- Status: Accepted
- Date: 2026-10-28
- Context: Recording needs microphones and system audio (WASAPI loopback) on Windows. The common `sounddevice` wheel does not expose loopback devices.
- Decision:
  - Use **PyAudioWPatch** (PortAudio with WASAPI loopback). Device enumeration runs in a worker and opens no stream; capture runs only after an explicit Start in a worker `record_audio` job.
  - The capture callback only enqueues blocks; a writer streams float32 WAV into `cache/recording/`. The worker reports peak/RMS/hold/clip telemetry every 80 ms through job progress data.
  - **Stop** (finish and keep) and **cancel** (discard) are separate signals (two named events). On success the engine chains an `import_audio` job (origin `recording`) so the recording becomes an ordinary immutable source.
  - For loopback, a silent WASAPI render stream on the mirrored endpoint is kept open so that Windows delivers continuous packets and pauses stay on the timeline. The render device must be the **WASAPI** entry, not the same-named MME entry.
  - Rates/channels are the device's native format; conversion happens at import.
- Consequences: A microphone blocked by Windows privacy settings produces a clear error. Recordings are never uploaded.
- Risks: Exotic devices (exclusive-mode only, >2 channels) are untested. Loopback only captures what Windows renders to that endpoint.
- Alternatives considered: sounddevice (no loopback), `soundcard` (loopback but heavier and less controllable), a browser `getUserMedia` recorder (cannot capture system audio, and keeps audio in the browser).

## ADR-0011 — Musical analysis: DSP analyzers, versioned sidecars, corrections in the manifest
- Status: Accepted
- Date: 2026-10-29
- Context: v0.2.0 needs tempo, beats, meter, groove, key, chords, melody and sections that later features (editing grid, generation, intro/outro repair) build on. Recognition models need approval and evaluation first, and results must never be invented.
- Decision:
  - **Analyzers:** NumPy-only DSP in `xsample.analysis` at 22.05 kHz mono with three streaming framers (rhythm 2048/256, pitch 4096/256, chroma 8192/2048). Audio is decoded by FFmpeg in bounded chunks, so memory follows the number of frames, not the samples (10 min: about 216 MiB peak worker memory). The analyzers run in an `analyze_audio` worker job (`public=False`, CPU, cancellable between chunks and stages). Results are labelled `backend: "cpu"`; nothing claims GPU use.
  - Methods: spectral-flux onsets; comb-weighted autocorrelation tempo with a log-normal prior and half/double candidates; dynamic-programming beat tracking with a time-varying period; off-beat phase check from low-band energy; beat-grid completion at the edges; meter/downbeats from low-band accent and chroma change; Temperley-style key profiles (natural-minor-aware) plus tonic evidence from bass and chord roots, and a phrase-start bass tie-break between relative keys; HMM local keys; beat-synchronous chord templates (maj, min, 7, maj7, min7, no-chord) with median flooring and Viterbi smoothing; harmonic-summation melody with whitening, fundamental gating and Viterbi tracking; Foote novelty sections.
  - **Results** are a versioned sidecar `analysis/results/<source_id>/<cache_key>.json` (`schema_version`, `analyzer_id`, `analyzer_version`, parameters, backend, timings, created time). `cache_key = sha256(media PCM SHA-256, analyzer version, schema version, parameters)`. A different working copy or analyzer version gives a different key, so stale results are never shown as current. A successful run deletes older sidecars of that source. Positions are integer samples at the project rate, relative to the source.
  - **Corrections** (beat grid: half/double/fixed BPM, offset, meter, downbeat shift; key; chord spans; genre/instrument tags) live in the manifest under `analysis[source_id]` and change only through `ProjectService.edit`. The API returns detected results, corrections and an *effective* view computed by the engine. Re-running analysis never touches corrections.
  - Manifest **format 2** adds `analysis`. Format-1 manifests load unchanged and are written back as format 2. v0.1.0 refuses format 2 with its existing "newer X-Sample" message.
  - Genre, instrument and vocal recognition return an explicit `unavailable` result with the reason until a model is approved, evaluated and adopted (a later ADR). Users can add tags manually.
  - Boundary measurements for intro/outro repair (requirement 13) are recorded as raw values only: edge sample, edge level, beat offset, position in the bar, chord at the edge and whether it is the tonic.
- Consequences: Analysis is fast (10 min of audio in about 13 s on the reference CPU) and needs no download. Accuracy is good on clean synthetic material, but much lower on real recordings (see `docs/EVALUATION.md`). The v0.2.0 real-audio acceptance targets are not met by DSP alone.
- Risks: Tempo octave and 4:3 errors on dense or drumless material; beat phase on solo instruments; seventh chords under a lead line; melody below C3 is not searched. Scores are not calibrated probabilities and the UI says so.
- Alternatives considered: librosa/madmom/Essentia (extra heavy dependencies and, for Essentia models, non-commercial licenses); learned beat/key/chord models (planned through ADR-0012 after approval and evaluation).

## ADR-0012 — Beat and downbeat tracking with Beat This! small (ONNX, DSP fallback)
- Status: Accepted (subject to approval of the v0.2.0 checkpoint)
- Date: 2026-10-29
- Context: DSP beat tracking misses the v0.2.0 targets on real audio (4:3 tempo locks on funk comping, off-beat phase on solo instruments, expressive classical tempo). Beat This! (CPJKU, ISMIR 2024) is a small transformer for beats and downbeats without a DBN; code and published weights are MIT. Evaluation of the "small" checkpoint was approved.
- Decision:
  - **Model:** `small0` (2.1 M parameters, 8.45 MB checkpoint, SHA-256 `6074be2c…d47b`, downloaded once with approval from the authors' JKU cloud share listed in the beat_this README). Its training data includes GuitarSet and 15 other datasets (GTZAN held out); some training audio is copyrighted or under limited CC licenses, which the license note shown to users states.
  - **Export:** `engine/tools/export_beat_this.py` (run in an isolated temporary venv with torch 2.15 CPU and beat_this at commit `b95c8ab`; torch is not an engine dependency) writes two ONNX files: a fixed `(1, 1500, 128)` export for CPU/DirectML and a dynamic-length export for pieces shorter than one chunk. DirectML cannot run the dynamic export (a Reshape fails); zero-padding short pieces to 1500 frames changes predictions (F 0.68 vs upstream on a 14 s clip), so short pieces use the dynamic export on CPU, as upstream does. Two export-only rewrites (autocast-free SumHead sum; rotary embedding without autocast decorators and in-place cache) give bit-identical outputs. The export is deterministic; the engine pins both files' SHA-256 and size (`beat_model.PINNED`) as the trust root.
  - **Install:** `engine/tools/install_beat_this.py` copies verified files to `%LOCALAPPDATA%\X-Sample\models\beat-this-small0-{t1500,dynamic}\` and mirrors them in `registry.json`. Nothing is downloaded by the engine.
  - **Pre/postprocessing in NumPy** (`analysis/beat_model.py`): streaming log-mel equal to torchaudio's `MelSpectrogram` (22.05 kHz, n_fft 1024, hop 441, 128 Slaney mels, 30–11000 Hz, `frame_length` normalisation = 1/√n_fft, `log1p(1000·x)`), upstream chunking (1500 frames, border 6, keep-first) and the "minimal" peak-picking postprocessor. End-to-end the pipeline reproduces upstream beat_this on real recordings (beat/downbeat F 1.000 vs torch, logits within 1e-4).
  - **Backends:** inference only in the `analyze_audio` worker via `runtime/adapters.py`. The engine requests DirectML when detection found it and the clip is ≥ 30 s; the worker then requires a strict session (CPU fallback disabled), profiles the first chunk (every node on DmlExecutionProvider) and compares it with CPU (tolerance 1e-2; measured ~1e-4). Any failure, including a DirectML runtime error mid-piece, reruns the whole piece on CPU and records the reason. Results report the backend that actually ran.
  - **Use in analysis:** model beats and downbeats replace the DSP grid unedited; tempo, tempo curve, meter, groove and syncopation are derived from them; onsets, harmony, melody and structure remain DSP. If the model is not installed the DSP tracker runs; if it is installed but cannot load, the job falls back to DSP and says why.
  - **Cache:** sidecar schema 2 records `beat_tracker` (method, model id/name, both SHA-256, license, backend, notes) and `timings.beat_model_s`. The cache key includes the model identity (both pins), so installing/removing the model makes earlier results stale; it excludes the backend because DirectML output is parity-checked against CPU.
  - **Resources (RX 5700 XT / Ryzen 7 3700X):** 30 s chunk 115 ms DirectML vs 720 ms CPU; 10 min of audio 4.1 s vs 15.1 s; ~570 MiB VRAM; worker peak commit 1.06 GiB (CPU) / 1.64 GiB (DirectML, includes the CPU reference session for the parity check), flat with duration. Job estimates: 768 MiB VRAM, 1.3/1.9 GiB RAM.
- Consequences: Better beats/downbeats on held-out real audio (MusicNet beat F 0.48 → 0.62) at a small, fixed cost; analysis gains an optional GPU path that is verified per run. Results on GuitarSet are not a held-out measurement.
- Risks: The minimal postprocessor has no tempo continuity, so metrical-level errors remain (MusicNet solo piano, Slakh track 20); training-data licensing must be reviewed by the user for commercial use; the 1500-frame attention makes CPU memory ~0.8 GiB.
- Alternatives considered: `final0` (78 MB, more accurate in the paper; not approved); madmom DBN postprocessing (non-commercial model license, extra dependency); `fold*` checkpoints for a fair GuitarSet evaluation (78 MB each, not approved); keeping DSP only.

## ADR-0013 — Instrument, vocal and genre tagging with PANNs MobileNetV1 (ONNX)
- Status: Accepted (subject to approval of the v0.2.0 checkpoint)
- Date: 2026-10-29
- Context: v0.2.0 requires multi-label instrument and genre tags with confidences, per-window activity, vocal presence, editable tags and uncertain results shown as uncertain. Candidates and licenses are in `docs/MODELS.md`; PANNs MobileNetV1 was approved (weights CC BY 4.0, code MIT, 23.6 MB). Cnn14, FMA and other models/datasets were not approved.
- Decision:
  - **Model:** `MobileNetV1_mAP=0.389.pth` from Zenodo record 3987831 (CC BY 4.0, Kong et al. 2020), 23,639,473 bytes, MD5 as published by Zenodo, SHA-256 `5f1d0943…271f`. AudioSet ontology, 527 classes, 32 kHz.
  - **Export:** `engine/tools/export_panns.py` in an isolated temporary venv (torch 2.15 CPU, torchlibrosa 0.1.0 hash-pinned, librosa 0.11, model code from `audioset_tagging_cnn` commit `d2f4b8c`, inspected before running). The graph starts after the STFT/log-mel layers and ends with the sigmoid; it is MobileNetV1.forward in eval mode, checked against the complete torch model. numba is replaced by a no-op module during export (Windows Application Control blocks its DLLs; the STFT and mel weights come from the checkpoint). One dynamic-length ONNX file, deterministic, pinned in `tagger.PINNED` (SHA-256 `0dfb5d1b…7544`, 19,383,221 bytes) as the trust root; `tools/install_panns.py` installs it from a verified local file. Torch is not an engine dependency.
  - **Front end in NumPy** (`analysis/tagger.py`): streaming 32 kHz log-mel equal to torchlibrosa (Hann 1024, hop 320, centre/reflect, power, librosa Slaney mel 64 bands 50–14000 Hz, 10·log10 with amin 1e-10). The analysis job decodes the source a second time at 32 kHz (the beat/DSP pass is 22.05 kHz and would lose 11–14 kHz).
  - **Windows and scores:** 10 s windows (the AudioSet clip length) with a 5 s hop, last window aligned to the end; pieces under 10 s are one window, under 1 s are not tagged (unavailable). Each X-Sample label aggregates AudioSet classes by max (e.g. Piano = Piano + Electric piano; Singing = Singing, Choir, Male/Female/Child singing). Piece score = highest window score; activity = merged windows ≥ the uncertain threshold. Thresholds fixed before evaluation: detected ≥ 0.5, uncertain ≥ 0.2. Scores are sigmoid outputs, not calibrated probabilities, and the UI says so.
  - **Honesty rules:** each tag carries `evaluated` (precision/recall measured on labelled held-out audio with ≥ 5 pieces each way). Genres may be reported as detected only when the evidence rule holds (≥ 10 pieces each way, precision ≥ 0.8, recall ≥ 0.5 at 0.5); none does, so genres are at most uncertain. Unavailable states remain for missing model, load failure and too-short audio.
  - **Backends:** worker only, via `runtime/adapters.py`. DirectML is requested when detection found it; the worker requires a strict session, profiles the first window (all nodes on DmlExecutionProvider) and compares with CPU (tolerance 1e-3; measured 3e-7); any failure reruns the piece on CPU and records why. The sidecar reports the tagger's backend separately from the beat model's.
  - **Cache and corrections:** sidecar schema 3 (`tagger`, `genres/instruments/vocals` as `TagsOut | Unavailable`, `timings.tagger_s`). The cache key includes the tagger identity (pinned file + label mapping, thresholds, windows and evaluated/evidence sets), so changing any of them makes results stale. Manifest format 3: tag corrections may be `vocal` and may reject a detected tag (`present: false`); the effective view merges user tags, detected and uncertain tags, minus rejected ones.
  - **Resources:** ~48 MiB VRAM; 10 min of audio: inference 0.38 s DirectML / 1.0 s CPU, tagging step 1.6 s / 2.1 s; worker peak unchanged with the beat model (models run in turn). Job estimates: +300 MiB RAM, 128 MiB VRAM (not additive to the beat model's).
- Consequences: Piano, violin and guitar are recognised on real acoustic recordings with high precision; other instruments, singing and genres are shown with explicit uncertainty or "not evaluated" until labelled data exists. Attribution for CC BY 4.0 is shown with every result (license string) and in `docs/MODELS.md`.
- Risks: Low recall on synthesised multi-instrument audio (BabySlakh); no ground truth for singing or R&B; AudioSet training audio comes from YouTube (the same kind of caveat as Beat This!); 10 s windows give coarse activity regions (5 s resolution).
- Alternatives considered: PANNs Cnn14 (327 MB, more accurate; not approved), YAMNet (Apache-2.0, lower mAP, TF conversion), EfficientAT (weights license unresolved), Essentia/MTG (non-commercial), CLAP (too large).

## ADR-0014 — Experimental CREMA chord recognition (ONNX, CPU, opt-in; DSP stays default)
- Status: Proposed (experimental; awaiting approval of the CREMA integration checkpoint)
- Date: 2026-10-29
- Context: DSP chord accuracy is below the 0.70 maj/min target on real audio (GuitarSet 0.43–0.70, Winterreise 0.67). The CREMA experiment (`docs/EVALUATION.md`) showed large gains on GuitarSet with a small, BSD-2-Clause model, but needed a production front end without librosa/numba/TensorFlow, pinned files, smoothing and key decisions made on development data only.
- Decision:
  - **Model:** bmcfee/crema commit `d46b867`, `model.h5` (SHA-256 `08b80e5b…a235`), BSD-2-Clause (the weights are part of the repository). Rebuilt as ONNX (opset 17) by `engine/tools/export_crema.py` from the HDF5 weights with `onnx.helper` in an isolated venv (h5py + onnx; TensorFlow is never needed and its DLLs are blocked by Application Control). The tool also evaluates the network in float64 NumPy with Keras 2.2 semantics as an independent reference. Deterministic export pinned in `chord_model.PINNED` (SHA-256 `21a6ea79…9253`, 2,118,013 bytes) as the trust root; `tools/install_crema.py` installs it from a verified local file into `models/crema-chord/`.
  - **Front end in NumPy** (`analysis/hcqt.py`): librosa 0.10's multirate CQT step by step (early downsampling, per-octave Hann wavelets in the FFT domain sparsified at 1 %, windowless STFT per octave, halving rate and hop), pumpp's harmonics 1 and 2, `amplitude_to_db(ref=max, top_db=80)`, `fix_length`. Streaming with bounded state. Only the half-band resampler differs (Kaiser FIR instead of soxr). Parity on 61 files: mean |Δ| 0.0009 dB, CREMA frame decisions 99.2–100 % identical. The job decodes the source a second time at 44.1 kHz.
  - **Opt-in:** `EngineSettings.chord_engine` (`--chord-engine crema` or `XSAMPLE_CHORD_ENGINE`), default `dsp`. The engine requests the model only when it is enabled and installed; job param `chord_model_dir`, +400 MiB RAM, no VRAM.
  - **CPU only:** DirectML runs the graph strictly without fallback and within 5.4e-6 of CPU, but 45 s vs 0.2 s per 10 min (sequential GRU steps).
  - **Vocabulary and decoding:** class probabilities summed into X-Sample's 61 states (maj6 → maj; min6, minmaj7 → min; 7, maj7, min7 kept; aug, dim, dim7, hdim7, sus2, sus4 and X dropped and the rest renormalised). Beat-synchronous mean of the frame probabilities, argmax; a beat-level HMM and a CREMA×DSP hybrid were evaluated and lost on the development data. Bass from the model's bass head when it is a chord tone with p > 0.5; a bass change starts a new segment.
  - **Key:** with model chords, the key uses CREMA's chords as tonic evidence and its pitch-class activations in place of the DSP chroma profile (`harmony.MODEL_KEY_EVIDENCE = "chords+pitch"`), chosen on development data.
  - **Inference:** pieces up to 25 min in one run; longer ones in 16384-frame chunks with 2048 frames of context (99.65 % frame agreement with whole-sequence inference), cancellation between chunks.
  - **Reporting and cache:** schema 4 adds `chord_recognizer` (method, model, SHA-256, license, backend, decoding, `experimental`, notes) and `timings.chord_model_s`. The cache key includes `chord_model.identity()` (pinned file, mapping, decoding, chunking) when the model is requested. A missing/invalid file, load failure or audio under one 93 ms frame falls back to DSP chords with a note. User chord corrections live in the manifest and apply on top of either recognizer. ANALYZER_VERSION is unchanged (DSP results are identical).
- Consequences: On development data chords improve strongly (synthetic 0.86 → 0.96, GuitarSet player 00 0.70 → 0.86). On held-out data they improve on GuitarSet player 03 (0.43 → 0.61) and are flat on Winterreise (0.67 → 0.68, 10 better / 9 worse); key improves on GuitarSet but drops on Winterreise (0.87 → 0.81). The 0.70 chord target is not met on independent data, so the model stays experimental and off by default.
- Risks: Training data are commercial pop/rock annotations (Isophonics, Billboard, RWC-Pop, uspop2002); the 2019 Keras weights have no TensorFlow reference run here (correctness rests on two independent implementations agreeing and on musically correct output); classical and jazz voicings regress on some pieces; the second 44.1 kHz decode adds ~3.5 s per 10 min.
- Alternatives considered: BTC (weights license unresolved); NNLS-chroma-style DSP front end (no download, uncertain gains); keeping CREMA's per-frame argmax (worse on development data); beat-level HMM smoothing (worse at every stay probability); CREMA×DSP geometric-mean hybrid (worse on development data, best on Winterreise — to be re-tested on new held-out data, not adopted).

## ADR-0015 — Conversational agent: LLM interprets, deterministic planner executes, measurements report
- Status: Proposed (v1.0.0 plan, 2026-11-04). First slice implemented 2026-11-12 under the sprint authorization: deterministic grammar, typed tool registry for timeline edits, one-edit executor and a report read back from the project (`engine/src/xsample/assistant`). The LLM interpreter, job tools, evaluator and refinement loop are not built.
- Date: 2026-11-04
- Context: Requirement 18 needs a local agent that interprets prompts, plans dependency-aware edits, executes them, evaluates, refines and explains. Small local LLMs (4–8 B) are unreliable planners and must never be the source of truth for whether something succeeded.
- Decision:
  - **Layers:** (1) *Interpreter*: the LLM, or in the first slice a deterministic grammar, emits a typed `EditRequest` (targets, protected elements, fidelity, scope in samples). It is validated against a strict schema (`extra="forbid"`), and invalid output is rejected and never executed. (2) *Planner*: deterministic code builds a DAG from a **tool registry**. Each tool declares its inputs, outputs, the elements it changes and preserves, its job kind, its RAM/VRAM estimates and its approval class. (3) *Executor*: runs nodes as ordinary jobs through `jobs/manager.py` (progress, cancellation, budgets, one GPU job at a time) and writes the result only through `ProjectService.edit` as a new project version. (4) *Evaluator* (ADR-0017). (5) *Reporter*: builds the explanation from the plan and the measured checks only. The LLM may phrase that text but cannot add claims; checks are rendered from data.
  - **Refinement:** at most 2 automatic passes per request, only for failures that have a declared corrective tool (e.g. limiter gain, re-render with a different seed). Anything else is reported as unresolved.
  - **Clarification:** asked only when the request is ambiguous against the schema (e.g. no target key given for "change the key"), or when a target conflicts with a protected element.
  - **Approval classes:** `none` (cheap, reversible), `confirm` (resource-intensive: more than a documented time/VRAM threshold, any model load larger than 1 GB), `sensitive` (voice conversion: consent required; any network use: not allowed by the agent at all). Destructive operations do not exist, because edits are versions, but deleting versions or files needs confirmation.
  - **Where it runs:** the LLM runs in a worker process like every other model (the API process never imports inference runtimes). Conversation, plans, evaluations and reports are stored in the project manifest, without audio content or tokens in logs.
- Consequences: Planning stays testable and reproducible. LLM mistakes are limited to interpretation, are visible in the plan preview, and can be corrected by the user.
- Risks: Prompt coverage depends on the tool registry; vague prompts lead to clarification questions; LLM load time adds latency.
- Alternatives considered: LLM tool-calling loop that plans and judges itself (not verifiable, can claim success falsely); cloud LLM (violates ADR-0001 by default).

## ADR-0016 — Fidelity as per-element preservation weights
- Status: Proposed (v1.0.0 plan, 2026-11-04)
- Date: 2026-11-04
- Context: Requirement 17 needs a 10–100 % control that has a real, testable effect on melody, rhythm/tempo, harmony, timbre, vocals, structure and identity, without pretending to be a measured similarity.
- Decision: The global setting F ∈ [0.1, 1.0] gives default weights w_e = F for the seven elements. The user may override each one. An element named as an explicit change target gets w_e = 0 for the changed attribute only (e.g. "change key" frees harmony's pitch level but not chord functions or melody contour). Each tool documents how it maps weights to parameters, for example: diffusion/denoise strength = 1 − w_identity; the share of source melody notes kept in re-voicing; quantization and groove-transfer strength from w_rhythm; whether chord substitutions are allowed (w_harmony below 0.5); stem wet/dry from w_timbre; section order fixed when w_structure ≥ 0.5. Each element has a measured preservation metric (melody: DTW pitch-contour distance; rhythm: beat F and onset deviation; harmony: chord overlap; timbre: PANNs-embedding distance; vocals: F0 contour and spectral distance on the vocal stem; structure: section boundary F; identity: embedding distance of the whole mix). Tests require these metrics to be monotonic in each w_e on fixed fixtures. The UI labels F as a "preservation setting" and shows the measured metrics next to it.
- Consequences: The slider has a defined effect that can be tested per tool.
- Risks: Metrics are proxies; monotonicity can fail for stochastic generators (tested over seeds, tolerances documented).
- Alternatives considered: a single wet/dry blend (does not preserve elements selectively); showing a "similarity %" (not calibrated).

## ADR-0017 — Post-edit evaluation harness and listening review
- Status: Proposed (v1.0.0 plan, 2026-11-04)
- Date: 2026-11-04
- Context: Requirement 19 and the honesty rules require that every result is checked and that failures are reported.
- Decision: After each plan run, an `evaluate_edit` job re-analyzes the output with the same analyzers as v0.2.0 plus the quality/mastering analyzers, and compares it with the request and with the source version. Checks have a status (`passed`, `failed`, `not_measurable`, `not_run`), the measured value, the threshold and its source. Thresholds are fixed in code before evaluation and documented. Checks cover: measurable prompt targets (BPM, key, presence/absence of an instrument via the tagger *with its evidence status*, duration); protected elements (null test on unchanged stems, ADR-0016 metrics); beat-grid continuity; key/chord compatibility; true peak, LUFS, clipping, DC, phase correlation; clicks/level jumps at joins; WER against edited lyrics when ASR is installed. Subjective criteria are `not_measurable` and are routed to a **listening review**: a blind A/B step in the UI whose ratings are stored locally in the project. Analyzer errors are known, so a check that depends on a detector below its accuracy target is reported with that caveat.
- Consequences: Reports can be audited; the agent cannot mark an edit successful without data.
- Risks: The analyzers' own error rates (`docs/EVALUATION.md`) limit how conclusive checks are; listening review needs the user's time.
- Alternatives considered: LLM-as-judge on text descriptions (not grounded in audio); CLAP score as the main adherence metric (weak, kept as supporting evidence only).

## ADR-0018 — Model orchestration for large models on 8 GB VRAM / 16 GB RAM
- Status: Proposed (v1.0.0 plan, 2026-11-04)
- Date: 2026-11-04
- Context: v1.0.0 adds separation, transcription, an LLM, possibly a generator and ASR. Together they exceed the reference machine, so they cannot stay resident.
- Decision: Keep one job per worker process and one GPU job at a time (ADR-0005). The planner orders GPU nodes so that the same model runs consecutively, and it may request a **persistent worker** for one model for the length of a plan run (backlog item), released at the end. Each model gets an ADR with measured VRAM/RAM per chunk, its CPU path and a strict DirectML probe before claiming GPU support. Native runners (llama.cpp or whisper.cpp with Vulkan) run as child processes of a worker, inside the same Job Object, with loopback-free IPC (pipes) and netguard-equivalent restrictions (no sockets). A faster GPU only reduces time; every core feature keeps a CPU path that completes within documented times.
- Consequences: Memory stays bounded; GPU claims stay verified per model.
- Risks: Model load times dominate short edits; native runners need their own placement checks.
- Alternatives considered: one long-lived inference server (shared failure domain, violates ADR-0007 isolation); loading several models concurrently (exceeds budgets).

## ADR-0019 — Reproducible setup: tracked model manifest, setup scripts, portable `.xsbackup`
- Status: Proposed (requirement 20, 2026-11-04)
- Date: 2026-11-04
- Context: The development PC is replaced in December 2026. Model sources live only in a machine-local `registry.json`; there is no setup automation and no portable backup of projects, models or evaluation data. Details and audit: `docs/MIGRATION.md`.
- Decision: (1) A tracked, versioned `runtime/model_manifest.json` lists each approved model: artifact hash and size, upstream URL and hash, license and redistribution terms, approval date, rebuild tool and environment pins, runtime, backends, resources, required/optional. A test keeps it identical to the `PINNED` trust roots, and `registry.json` is derived from it. (2) The PowerShell scripts `verify-environment`, `setup-windows`, `restore-models` and `run-smoke-tests` are idempotent and need no administrator rights. They install only from lockfiles, and download a model only when its manifest entry is approved **and** its id is named on the command line, after showing the URL, size and license. (3) `xsample backup create|verify|restore` writes a ZIP64 `.xsbackup` with a manifest listing relative paths, SHA-256, categories and schema versions. Restore validates paths, verifies hashes, stages and then moves files into place, refuses newer project formats, marks stale sidecars, and excludes secrets and machine-specific caches.
- Consequences: A clean clone can be rebuilt and verified, and private state moves between machines without passing through Git.
- Risks: ONNX re-export may not be bit-identical on another machine, in which case the pins reject it and the backup copy is used; Windows Sandbox needs administrator rights to enable; OneDrive-redirected `Documents` folders.
- Alternatives considered: Git LFS or GitHub release assets for weights (licenses allow it for the current models, but it puts large files on GitHub; possible later with approval); plain directory copies (no integrity or version checks); Docker/WSL (DirectML and WASAPI need native Windows).

## ADR-0020 — Separated stems as immutable, derived project sources (manifest format 4)
- Status: Accepted by the owner (design approved 2026-11-05) and implemented in S2, see the notes at the end of this entry.
- Date: 2026-11-05
- Context: S1 (`separate_audio`) produces temporary stems in `cache/tmp/separation/<run_id>/` that a later sweep may remove. They must become durable project material without breaking ADR-0006/0009 (originals immutable, integer-sample positions, manifest changed only through `ProjectService.edit`), and without breaking existing projects (format 1-3). There is no undo/redo in the engine yet (ROADMAP: "undo/redo as operations"); `history` is an append-only log, not an inverse stack.
- Decision:
  1. **A stem is a `Source`.** Every feature that already takes a source (clips, samples, peaks, playback, export, analysis) works on stems unchanged. `Source` gains an optional `derived` record (parent source id and PCM hash, stem name, provenance key, model id/version/identity/backend, segment and overlap, re-sum error, `test_double`, a snapshot of the model's license evidence, creation time, schema). `origin` gains the value `"separation"`. Both changes are additive: `derived` defaults to `None`.
  2. **Storage.** The stem file is the stored original: `sources/<file sha256>.wav` (float32 WAV, read-only, content-addressed). Its `media` points at the same file (project rate and channels already match, validated at promotion), so no second copy exists. Peaks go to `analysis/peaks/` as for any source. Positions stay integer samples at the project rate.
  3. **Identity.** `Source.id` = `src_` + first 12 hex of the provenance key (parent PCM hash, model identity and version, parameters, stem). Promoting the same separation twice finds the existing source and adds nothing (idempotent). `sha256` is the file hash (it changes with libsndfile's header timestamp); `derived.pcm_sha256` is the reproducible sample hash used for dedupe and repair.
  4. **Atomic promotion.** The engine verifies each staged file (size, SHA-256, PCM hash, frames, rate, channels) and the staged peaks; renames files from staging into `sources/` and `analysis/peaks/` (same volume, no copy, no extra disk); then applies **one** `ProjectService.edit` that adds all stems of the run and one history entry `separation.add` listing the new source ids and the run key. Files first, manifest last: a crash between them leaves harmless unreferenced content-addressed files, which `verify` already reports and a repeat promotion adopts. Nothing is promoted if any stem fails verification.
  5. **Undo/redo compatibility.** Every change is a pure manifest edit whose history entry names exactly what it added, so an inverse is derivable (remove those source ids). Removing a stem is a manifest edit only and is refused while a clip, sample or analysis correction references it; files are never deleted by an edit, so redo restores the same source. Reclaiming unreferenced stem files is a separate, explicit "purge" with a retention period.
  6. **Missing and corrupt files.** Opening a project checks existence and size of stem files; the `verify_project` job also checks SHA-256. A stem that is missing or damaged is reported per source (`ok | missing | damaged`), blocks playback and export of clips that use it with a message naming the stem, and never blocks opening the project. Repair is deterministic: re-running the same separation yields the same PCM hash, and promotion restores the file; otherwise the user removes the stem.
  7. **Licensing travels with the audio.** `derived.license` and `derived.test_double` are stored with each stem. A publishing check walks clips to sources to `derived` parents and refuses anything with unresolved or restricted rights or a test double (`provenance.publishing_blockers`).
  8. **Compatibility.** `FORMAT_VERSION` becomes 4. Format 1-3 manifests load unchanged (no `derived`) and are written back as 4, as format 1 and 2 are today. A format-4 manifest is refused by older engines with the existing "newer X-Sample" message; the `.bak` copy is the rollback. Integrity rules added: a derived source's parent exists; its `media.path` equals `stored_path`; a derived source is never its own ancestor. `.xsbackup` already covers `sources/`, so stems are included.
- Consequences: One mechanism for imported and derived audio; stems cost disk (float32 stereo 44.1 kHz is about 10.6 MiB per minute per stem, so a 10-minute track with 4 stems is about 420 MiB); no feature needs to know about separation.
- Risks: Large projects; a future need to store stems in another format (the content hash then changes, the PCM hash does not); a purge must never remove a file referenced by an older `.bak` manifest (hence the retention period); the `Source` validators for `size_bytes`, `format_name` and `codec` need a derived-aware relaxation.
- Alternatives considered: (a) a separate `stems` collection in the manifest (every consumer needs a second code path); (b) storing stems only in the cache and regenerating on demand (not reproducible across model changes, slow on CPU, and the project would silently change); (c) 24-bit FLAC storage (about half the size, but it quantizes the model output, so the PCM hash and re-sum check would describe the stored data; kept as an option once a real model exists); (d) copying instead of renaming from staging (doubles peak disk).
- Implementation notes (where S2 differs from or adds to the design above):
  1. **Deterministic stem files.** libsndfile stamps float WAV headers with the write time, so identical separations gave different file hashes and "repair by re-running" would have changed the file name. The S1 sink now uses its own fixed-layout float32 WAV writer (`separation/wavio.py`); identical samples give identical bytes, so the file SHA-256, the file name and the repair are stable. The PCM hash is kept as a second, format-independent hash.
  2. **Rebuilding a stem makes no second copy.** The existing rebuild path decodes the original into `cache/media`, which would break "media is the stored file". `ImportParams.origin` accepts `"separation"`, and a rebuild with that origin only re-checks the stem's checksum and rebuilds its waveform data.
  3. **Staged stems survive the project-open cleanup.** `clean_stale_temp_files` wiped all of `cache/tmp` on open, including a staged run that was mid-promotion. It now skips `cache/tmp/separation`; the service finishes interrupted promotions (runs whose files already sit in `sources/`) on open, and the 24-hour sweep removes the rest.
  4. **Use-time integrity.** Opening a project checks existence and size only (status `ok | needs_rebuild | missing_original | damaged`); exports always re-hash a stem's full SHA-256; previews reuse a hash for at most 30 seconds per (path, size, modification time). A missing or changed stem is refused with a message naming it. **Known limit:** an edit that keeps the size and restores the modification time can go unnoticed by a preview for up to 30 seconds (and a file changed between a check and the read is not seen); exports, `verify_project` and memo expiry catch it, and stems are read-only, project-private files. `verify_project` reports stems like any source.
  5. **Closed project.** When the project was closed or replaced before a job ends, only that run's validated staging folder under `cache/tmp/separation/<run_id>/` is removed. The manifest, `sources/`, peaks and every other file of the closed project are not touched.
  6. **Disk protection.** The worker refuses to start unless the stems plus a margin (10 percent, at least 256 MiB) fit on the project volume; promotion checks again for the peaks and manifest rewrite before it moves anything.
  7. **No undo/redo is claimed.** The engine has none. Stem changes write one history entry each (`separation.add`, `separation.remove`) that names exactly what changed, so an inverse can be built later; stem files are never deleted by an edit.
  8. **API schema.** `Source.derived`, the `"separation"` origin and the `damaged` status flow into the generated OpenAPI schema, so `ui/src/api/schema.d.ts` was regenerated. No route and no UI code changed (S3/S4).
  9. **Future work: safe garbage collection.** Removing a stem from the manifest keeps its files, and failed or superseded runs can leave unreferenced `sources/<sha>.wav` and `analysis/peaks/*.npz` files. A later milestone must add an explicit, user-confirmed cleanup that lists candidates (files no source references, with sizes), refuses anything referenced by a manifest, a backup in progress or a running promotion, never follows links, and deletes nothing automatically. Nothing of the kind is implemented in S2.

## ADR-0021 — Source separation API: engine-enforced rights, hidden test doubles, no paths
- Status: Accepted by the owner (decisions approved 2026-11-05); implemented in S3.
- Date: 2026-11-05
- Context: S1/S2 can separate audio and store stems, but nothing exposes it. The UI must be able to start, follow, list and remove separations without holding any rights or audio logic, and without ever being shown a filesystem path.
- Decision:
  1. **Routes** (all behind the token, Host and Origin checks): `GET /api/separation/models`, `POST /api/project/sources/{id}/separate`, `GET /api/separation/jobs/{id}`, `GET /api/project/stems[?source_id=&verify=]`, `DELETE /api/project/stems/{id}`. Cancellation uses the existing `POST /api/jobs/{id}/cancel`. `separate_audio` stays `public=False`: `POST /api/jobs` cannot start it.
  2. **Test separators are a development switch.** `EngineSettings.enable_test_separators` (CLI `--enable-test-separators`, hidden; default off) controls whether test doubles are listed and runnable. With it off, a test double answers exactly like an unknown model id (404). When on, every listing says `genuine_separation: false` and carries the note that it does not separate vocals or instruments.
  3. **Purpose per request, enforced in the engine.** `local_edit` and `publishing` are accepted (`research_eval` needs a recorded owner approval no endpoint can give). `registry.purpose_blockers` is the single rule: the license evidence decides, and a test double is never publishable. It runs in the route (403 with the reasons), again when the worker opens the model, and again when listing a stored stem (`blockers_for_derived`, from the license snapshot saved with the stem).
  4. **Only original audio is separated.** A stem as input is refused (422). A damaged or missing source is a 409, a sample-rate mismatch with the model 422, too little disk 507. The route checks before submitting; the worker checks again.
  5. **One separation per project at a time.** An identical request while one runs returns that job; a different one is a 409. The check and the submit share a lock.
  6. **No paths.** Responses carry source ids, stem names, hashes and statuses; the job view omits project, staging and media paths; the generic `/api/jobs` routes replace a separation's params and result with the same safe summary.
  7. **Promotion outcome on the job.** The engine records what `apply_separation` returned (`done`, `discarded`, `failed`, with added/existing/repaired/adopted ids). A job that has succeeded but whose stems are not yet in the project reports `promotion.status = "pending"` and `complete = false`; clients wait for `complete`. A single `phase` field names the stage: `processing`, `failed`, `cancelled`, `promotion_pending`, `promoted`, `discarded` (project closed) or `promotion_failed`; only `promoted` means the stems are in the project. The promotion code itself is unchanged.
  7a. **Ownership.** A separation job belongs to the project it started in. While a different project is open its id answers 404; with no project open the view is still served, so a client can learn that stems were discarded after a close. Job ids are 12 hex characters validated by pattern; no response contains a run id or any staging path.
  8. **Stem removal** reuses `ProjectService.remove_stem` (409 while a clip, sample, correction or derived stem refers to it; files stay on disk). Listing reports `usage` and `removable` so the UI need not guess.
  9. **Integrity in the listing.** The default listing checks existence and size; `verify=true` re-hashes each stem (uncached). The cheap check cannot see a same-size, mtime-preserving edit (see ADR-0020 note 4).
- Consequences: the UI (S4) only displays what the engine states. Garbage collection of unreferenced stem files remains future work; no route deletes files.

## ADR-0022 — Placing existing sources on tracks: one atomic, sample-exact edit
- Status: Accepted by the owner (approach approved 2026-11-05); implemented as S4-1.
- Date: 2026-11-05
- Context: Importing is the only way a source got a clip. Separated stems are sources that already exist, so the editor needs to put them (and any other source) on the timeline without copying or processing audio.
- Decision: `POST /api/project/placements` takes `{at, items:[{source_id, track_id?, name?}]}` (1-16 items, strict fields, integer samples). Every item starts at `at` with `source_in = 0` and the full decoded length, so stems of one run, which share the parent's length, are aligned to the sample. The whole request is one `ProjectService.edit` (all or nothing, history entry `source.place`). Files are checked before the edit: a missing or damaged source, a stem whose full SHA-256 no longer matches (never the preview memo), or a source that needs rebuilding is a 409; the edit re-checks that the project and each source's audio are the ones that were checked, so a concurrent change cannot slip in. Overlap on an explicit track is refused; without `track_id` a new track is created (default name `stem (parent)` for stems). The clip only refers to the source, so provenance and the license snapshot stay with the source; the response reports each stem's `publishable` and blockers for display. No manifest change: format 4 and older projects work unchanged.
- Consequences: the editor can group stems by `derived.parent_source_id` without storing groups. Local export is not affected; publishing gates remain separate (S7).

## ADR-0023 — Linked clips: edits that keep stems in step (manifest format 5)
- Status: Accepted (authorized by the owner 2026-11-12 under conditions: older projects readable, deterministic tested migration, no data loss, backup intact, nothing linked unexpectedly, no silent corruption); implemented as S4k.
- Date: 2026-11-12
- Context: Stems of one run are placed sample-aligned (ADR-0022), but each clip was edited alone, so one move or trim desynchronized them.
- Decision: `Clip.link_id` (optional, `lnk_` + 10 hex). A placement of two or more sources gives its clips one link. `move`, `trim`, `reset-trim` and the new `split` act on every member in one `ProjectService.edit` (all or nothing); `linked: false` edits one clip and keeps the link; `delete` is single unless `linked=true`; `unlink` and `POST /api/project/links` remove and create links (a new link needs clips on different tracks covering the same range). A split keeps the left halves in the old link and puts the right halves in a new one.
- Compatibility: `FORMAT_VERSION` becomes 5. The field is additive: format 1-4 manifests load unchanged with no links, are not rewritten on open, and are written as 5 on the next edit with the previous manifest kept as `.bak`. Engines that know format 4 refuse format 5 with the existing "newer X-Sample" message. A malformed `link_id` fails validation; the existing announced `.bak` recovery applies. Sources and audio files are never touched. Backups carry links because they carry the manifest.
- Consequences: existing clips behave exactly as before. Stem groups shown in the UI stay derived from the parent source; the link is only what editing uses.

## ADR-0024 — Undo and redo as restored editable state, kept beside the manifest
- Status: Accepted (roadmap item [V], sprint authorization 2026-11-12); implemented.
- Date: 2026-11-12
- Context: Edits were logged in `history` but could not be reversed. The roadmap asks for undo/redo of every edit kind across save and reopen, restoring the previous state exactly.
- Decision: Every `ProjectService.edit` that changes the editable state (project name, tracks, clips, samples, analysis corrections) pushes the state before it on an undo stack (100 steps; consecutive fader updates of one track are one step). `POST /api/project/undo` and `/redo` restore a stored state as a new, logged edit (`history.undo`, `history.redo`) through the same validation and atomic save as any edit. Sources, audio files, export records and the edit log are never part of a step, so undo cannot remove audio: undoing an import removes its track and clip and keeps the source. A step whose state no longer validates (a clip of a stem that was removed since) is refused with a 409, dropped, and changes nothing. The stacks are written to `project.json.undo` after each save, tagged with the project id and manifest revision; a missing, unreadable or mismatched file means empty stacks, never an error. No manifest change (format 5 stays).
- Consequences: undo works across save, reopen and backup/restore (the file is inside the project folder). Restoring a manifest from `.bak` or editing with an older engine invalidates the stacks, which is the safe outcome.
- Not included: named project versions; undo of source removal (the source would have to come back); undo of exports (files are never deleted).
- Alternatives considered: inverse operations per edit kind (more code and one more place to get linked edits wrong; the state is small); stacks inside the manifest (a format step for advisory data).

## ADR-0025 — Local generation: ACE-Step 1.5 through acestep.cpp on Vulkan, and a rule-based arranger (manifest format 6)
- Status: Accepted (owner's sprint brief, 2026-11-15); implemented.
- Date: 2026-11-15
- Context: Create offered six generative capabilities and none worked. The reference GPU is an RX 5700 XT (no CUDA); DirectML has not run a model of this size here; output must be usable commercially, so research-only or non-commercial weights cannot be enabled.
- Decision: Generation runs in worker processes that start pinned command-line programs as children: `ace-lm` and `ace-synth` from acestep.cpp (built from a pinned commit with Vulkan; MIT code and MIT GGUF weights) for music from text, instrument and vocal stems over a recording, transformation and reference conditioning; and FluidSynth with the GeneralUser GS SoundFont for parts written by a rule-based arranger from the analysis. Model files are verified against `generation/runtime.py` `PINNED` before use; the engine downloads nothing (`tools/install_generation.py` does, on request). A result is a take in `generated/<run id>/` and becomes project content only when accepted (origin `generated`, provenance in `Source.generation`, manifest format 6 with `Project.lyrics`). One fidelity value drives every operation that has a preservation control and says so where the model has none. Vulkan is used when detected and each child's output is checked; the language model falls back to CPU when its text fails the check. Stem separation stays blocked: no model has cleared rights.
- Consequences: the API process still never runs inference; ONNX Runtime is not involved, so `runtime/adapters.py` does not apply to these jobs and the Vulkan path is verified by comparing against CPU output, not by ORT profiling. Generation jobs have their own worker memory limit (12 GiB). Format 6 is not readable by older engines.
- Not included: separation, in-place vocal replacement, a conversational language model (a fixed intent parser is used and labelled), continuation or region repainting, effects.
- Alternatives considered: ACE-Step through PyTorch (no usable GPU backend on this machine); MusicGen and Stable Audio Open (non-commercial weights); DirectML ONNX exports of ACE-Step (none exist, weeks of work); a cloud service (violates local-first, costs money).

## ADR-0026 — Structured Composition: a rule-based composer as a generation engine
- Status: Accepted (owner's v0.3.0 brief, 2026-11-15); implemented.
- Date: 2026-11-15
- Context: The first release ("Quiet Hours" v1) passed the owner's listening review. It was a hand-written score rendered by a command-line tool (`tools/produce_release.py`); Create could only ask ACE-Step for one stereo recording, which has no separate instruments. The owner wants complete pieces with independently editable instrument tracks from the Create page, without scripts.
- Decision: `generation/composer.py` generalises that score: the same form, harmony (as scale degrees), accompaniment patterns, velocity/timing/pedal/expression shaping and ritardando ending, for any key, tempo (40-200 bpm), length (10 s to 10 min) and choice of nine instruments, in four feels (ballad, pop, jazz, ambient). Melodies are written by rule from a seed (chord tones on beats 1 and 3, joined by scale steps). `generation/brief.py` reads a description with keywords and reports what it understood and what it assumed. A new job kind `compose_music` (`generation/compose_job.py`) writes the score in a worker, renders every part by itself with the pinned FluidSynth and SoundFont, levels the parts and leaves 3 dB of headroom, in blocks. The take holds the mix (for listening), one file and one MIDI file per instrument and `score.json` with every note. Accepting it imports the parts in score order as separate tracks through a chain of `import_audio` jobs. Create offers Automatic, Structured Composition and AI Audio Generation, and names the engine it will use and why.
- Consequences: deterministic for a seed; a 3-minute piece for four instruments takes about 15 s on the reference CPU. It is never described as a neural model. Pan and reverb are set at the synthesizer until the Editor has pan and effects. The keyword reader is not a language model and says so; the conversational assistant (v0.3.0 phase 3) is to replace it for free-form requests. The SoundFont's sample provenance caveat (docs/FIRST_RELEASE.md) applies to every composition.
- Not included: vocals, editing notes in the GUI, regenerating one section or one instrument (the stored score makes both possible), meters other than 4/4.
- Alternatives considered: asking ACE-Step for one stem at a time (its stems are not reliably the instrument asked for, docs/GENERATION.md, and cannot be revised note by note); keeping the score as a per-piece Python file (needs a programmer for every piece).
- Addendum, instrument revisions (2026-11-16, owner's phase 3 brief): one instrument of a composition already in the project can be changed from its stored score (`generation/revise.py`, `POST /api/project/compositions/revise`). *New version*: the part is written again with a different variation of its accompaniment pattern or line (`Spec.variations`; every other part, and the original score for variation 0, stays byte-identical, checked over all styles and line-ups), optionally only in chosen sections (the new notes are used inside them, the old ones elsewhere). *Another instrument*: the part's role is played by another instrument (`Spec.roles`). *Add*: a new part is written against the stored harmony. Each is a take (one stem, its MIDI, `score.json` of the revised piece, a mix with the current parts for listening); accepting it puts the new source in place of the old one in the same clips (positions, gains, fades and effects kept, `replace_source_in_clips`), or on a new track for an added instrument, as one undo step; the old source stays in the project. Removing an instrument is removing its track. Sections are the score's sections; regenerating part of a section is not offered.

## ADR-0027 — Mixing in the engine: pan, clip gain and fades, track effects, master gain, mastered and MP3 exports (manifest format 7)
- Status: Accepted (owner's v0.3.0 brief, 2026-11-15); implemented.
- Date: 2026-11-16
- Context: The Editor had track gain, mute and solo only. The v0.3.0 brief asks for pan, fades, equalisation, reverb, delay, compression, master gain, loudness and a compressed export, from the interface, saved with the project and identical in preview and export.
- Decision: The engine stays the only place that mixes (the UI holds no audio processing). `Track.pan` (balance) and `Track.effects` (three-band equaliser, compressor, delay, reverb, in that order after the track gain), `Clip.gain`, `Clip.fade_in`/`fade_out` (samples, raised cosine) and `Project.master.gain` are manifest fields with neutral defaults. `audio/effects.py` implements the effects in NumPy as functions of the audio around a block (history and look-ahead read from the sources), never of state carried between blocks: a linear-phase FIR equaliser, a compressor whose level steps sit on a grid fixed to the timeline, echoes as shifted copies, and a reverb that convolves with a fixed-seed decaying-noise impulse response. A region rendered alone therefore equals that region of the full render (tested to float rounding; 2e-3 with the compressor). Tracks without effects take the old path and are bit-identical to before. Exports gain MP3 (FFmpeg libmp3lame, 192 or 320 kbit/s) and an optional master (`audio/mastering.py`: gain to a loudness target under -1 dBTP, a limiter only when needed, at most 3 dB of limiting, otherwise the result is quieter than the target); every export's loudness and true peak are measured and stored in its record.
- Compatibility: `FORMAT_VERSION` becomes 7. Additive: format 1-6 manifests load unchanged, sound the same, are not rewritten on open and are written as 7 on the next edit. Undo steps stored by an older engine have no master and leave it as it is.
- Consequences: a preview with effects costs more (measured: 120 s of a four-track mix with reverb, delay, compressor and equaliser in 3.9 s on the reference CPU); memory is bounded by the block (262144 frames plus context), not by the duration. Effects run in the API process for previews, as mixing already did; this is NumPy, not model inference.
- Not included: effect tails after the end of the timeline (an export ends where the last clip ends), crossfades between overlapping clips as an operation (two fades do it by hand), automation, a master effect chain, live metering during playback, effect drawings on the timeline.
- Alternatives considered: Web Audio effects for the preview and separate engine code for the export (two implementations that would differ, and the brief asks for effects in exports); FFmpeg filters for everything (no access to a region with correct history, and a second process per preview); IIR filters with carried state (a preview starting mid-piece would differ from the export).


## ADR-0028 — The assistant's language model proposes, the engine checks, the user confirms
- Status: Accepted (owner's phase 3 brief, 2026-11-16); implemented. Extends ADR-0015's first slice with the language model it left out.
- Date: 2026-11-16
- Context: The owner authorised one open-weight GGUF instruction model (preferably 3-4 B) and a llama.cpp runtime, for an assistant that operates real projects through validated structured actions, never shell commands or direct file access, with preview, confirmation and undo.
- Decision: Qwen3-4B-Instruct-2507 (Apache-2.0), Q4_K_M GGUF from lmstudio-community at a pinned revision (2,497,280,448 bytes), run by llama.cpp `b12435` (MIT, official Windows Vulkan build, 38 MB) through `llama-completion`, as a child of a worker (`assistant_plan`, `public=False`, 8 GiB job memory limit), on the RX 5700 XT through Vulkan with CPU fallback. Both files are pinned in `assistant/llm.py`; `tools/install_assistant.py` fetches them on request; the engine downloads nothing. The acestep.cpp build is not reusable (its ggml has no llama.cpp chat runner). `assistant/planner.py` builds, for the open project, a prompt (tracks, levels, pan, effects, clips, the composition, its sections and instruments; never audio) and a JSON schema that llama.cpp turns into a grammar: the output can only be a short reply and up to 8 actions from a fixed list of 23 (gain, pan, mute, solo, effects, fades, clip gain, master gain, rename, remove, split, move, trim, delete, new version of a part, another instrument, add an instrument, export, save, undo, redo), with track, section and instrument names as enumerations of what exists and numbers in the engine's ranges. The engine then checks every proposed action again (`resolve`): names to ids, seconds to samples, decibels to gains, refusals with the reason. The user sees the plan, can untick steps, and runs it (`POST /api/assistant/execute` by plan id; the client never sends actions back). Edits go through the ADR-0015 tool registry as one edit and one undo step; generation and export steps start the same jobs as the Editor's buttons (`EngineState.actions`); a generated part is a take that must still be accepted. Removing a track and exporting are marked for attention.
- Consequences: a request takes seconds on the GPU (measured in `docs/V030.md`). Greedy decoding with a fixed seed gives the same plan for the same project and request. The model can misread a request; the plan shows what will happen in the engine's words before anything runs, and undo reverses an edit.
- Not included: multi-turn plans that wait for a generation to finish before the next step, the model listening to audio, an evaluator that measures the result and refines it (ADR-0015's later slices), lyrics and vocals through the assistant.
- Alternatives considered: Llama 3.2 3B (Llama community licence, not Apache), Phi-4-mini (MIT, 3.8 B; not compared on our requests; Qwen3-4B-Instruct-2507 was chosen for its published tool-use results and Apache licence), llama-server with an OpenAI-style tool API (a resident server process, more surface; one constrained completion per request is enough), free-form tool calling without a grammar (unparseable or invented actions).

## Backlog (decisions not yet made)
- Desktop packaging: Tauri vs Electron vs browser-only.
- Specific models per feature (separation, transcription, voice conversion, generation) and their licenses.
- Real-time playback engine location (engine-side audio output vs Web Audio), required before Phase 8.
- Persistent per-model workers for interactive latency.
- Plugin (VST3) hosting.
