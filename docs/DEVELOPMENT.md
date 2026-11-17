# X-Sample development guide

This is the tracked, tool-neutral source of the project's rules, for people and for coding
assistants alike. Assistant-specific files (`CLAUDE.md`, `AGENTS.md`, `.claude/`, `.codex/`,
`.mcp.json`) are local only since 2026-11-04. They may point here, but they must not be the
only place a rule lives. Planning: `docs/ROADMAP.md`, `docs/V1_PLAN.md`. Decisions:
`docs/DECISIONS.md`. Models: `docs/MODELS.md`. Accuracy: `docs/EVALUATION.md`. Migration and
backups: `docs/MIGRATION.md`. Approved checkpoints: `docs/CHECKPOINTS.md`.

X-Sample is a local-first AI music sample editor. You capture or import audio, analyze it,
separate stems, replace vocals or lyrics, transform genre, generate instruments, control
fidelity, and edit in a multitrack timeline. Everything runs on the user's machine by default.

## Prerequisites and setup (Windows 11)

| Tool | Tested | Minimum | Install (user scope where possible) |
|---|---|---|---|
| Git | 2.55 | any recent | `winget install --id Git.Git -e` |
| uv | 0.12.5 | 0.5 | `winget install --id astral-sh.uv -e` |
| Python | 3.12.14 (uv-managed) | 3.12.x | `uv python install 3.12` (done by setup) |
| Node.js / npm | 24.19 / 11.17 | 22 | `winget install --id OpenJS.NodeJS.LTS -e` |
| FFmpeg + ffprobe | 9.0.2 full build (gyan.dev) | 6, with mp3/flac/vorbis/aac decoders and `aresample`/`sine` filters | `winget install --id Gyan.FFmpeg -e` |
| GPU driver | AMD Adrenalin 32.0.21045.16010 | DirectX 12 | vendor driver |

No administrator rights are needed after these tools are installed. Then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify-environment.ps1 -PrereqOnly
powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1 [-ModelsBackup <file.xsbackup>]
powershell -ExecutionPolicy Bypass -File scripts\run-smoke-tests.ps1 [-Full]
powershell -ExecutionPolicy Bypass -File scripts\start.ps1          # built UI served by the engine
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1            # Vite hot reload + engine
```

Run the engine CLI as `uv run python -m xsample.cli …`. The generated `xsample.exe` launcher
in a fresh venv can be blocked by Windows Application Control; that happened on the reference
machine on 2026-11-04.

### Environment variables

| Variable | Meaning |
|---|---|
| `XSAMPLE_DATA_DIR` | Data root: models, model sources, evaluation datasets, caches. Default `%LOCALAPPDATA%\X-Sample` |
| `XSAMPLE_PROJECTS_DIR` | Where new projects are created. Default `~\Documents\X-Sample Projects`; use a local, non-OneDrive folder |
| `XSAMPLE_CHORD_ENGINE` | `dsp` (default) or `crema` (experimental, ADR-0014) |
| `XSAMPLE_TOKEN` | Per-launch API token, set by the scripts; never stored |
| `XSAMPLE_EXPECT_GPU` | Adapter name the `-m gpu` tests must verify (default "RX 5700 XT") |
| `XSAMPLE_BLOCK_NETWORK` | Network guard for workers and tests |
| `XSAMPLE_HW_SECONDS` | Duration of the `-m hardware` recording tests |
| `VITE_ENGINE_URL` | Engine URL for the Vite dev server (set by `dev.ps1`) |

## Hardware profiles (configurable)

Hardware is a profile, not a constant in the code. Tests and scripts read the expected adapter
from `XSAMPLE_EXPECT_GPU` or from detection, so a new machine needs no code changes.

| Profile | Machine | Role |
|---|---|---|
| `ref-2026` | Windows 11 Pro build 26200; AMD Ryzen 7 3700X (8C/16T); 16 GB RAM planned (the OS currently reports 23.9 GiB); **AMD Radeon RX 5700 XT, 8 GB, RDNA1 (gfx1010)**, driver 32.0.21045.16010; no NVIDIA GPU | **v1.0.0 compatibility reference.** Core features must work and be verified here: CPU fallback, plus DirectML where verified |
| `dev-2026-12` | New development PC, arriving December 2026; CPU/GPU **not confirmed yet** | Development machine. A faster GPU may only speed things up and must never become a hidden requirement |

Until the owner confirms otherwise, v1.0.0 GPU acceptance means `-m gpu` passing on the
RX 5700 XT (`XSAMPLE_EXPECT_GPU="RX 5700 XT"`). CUDA and ROCm are never assumed.

## Architecture

```
engine/                     Python 3.12 package `xsample` (uv-managed, uv.lock committed)
  src/xsample/
    config.py               EngineSettings (port, token, budgets, data dir)
    cli.py                  serve, export-openapi, doctor, smoke, models, backup
    netguard.py             blocks non-loopback sockets (tests, workers)
    api/                    FastAPI app; security.py = token/Host/Origin/CORS/headers (ADR-0008)
    jobs/                   kinds.py (allow-listed job kinds, param schemas, estimates), manager.py
    workers/                worker entry, tasks, Windows Job Object, named-event cancellation
    audio/                  ffmpeg probe/decode, import, peaks, render/export, capture, meter
    analysis/               DSP analyzers, versioned sidecars, corrections (ADR-0011); Beat This!
                            (ADR-0012), PANNs tagger (ADR-0013), CREMA chords + HCQT (ADR-0014)
    generation/             ACE-Step 1.5 via acestep.cpp children, arranger + FluidSynth, takes
                            (ADR-0025, docs/GENERATION.md)
    project/                layout, manifest schema, atomic store/recovery/lock, edit ops, service
    runtime/                CPU/DirectML/Vulkan adapters, probes, registry, model_manifest
                            (tracked, ADR-0019), Windows GPU detection
    maintenance/            doctor, smoke, model restore (fetch/rebuild), backup/restore (ADR-0019)
  tests/                    pytest; `gpu` and `hardware` markers are opt-in
  tools/                    evaluation, export and install tools (exports run in isolated venvs)
ui/                         React 19 + TypeScript 5.9 + Vite 7; src/api/schema.d.ts is generated
scripts/                    start, dev, setup-windows, verify-environment, restore-models,
                            run-smoke-tests, backup-state, restore-state, migration-acceptance
docs/                       roadmap, plan, decisions, models, evaluation, migration, checkpoints
```

## Rules

- **The API process never imports onnxruntime or touches the GPU for inference.** All
  inference, detection and probes run in worker processes (`python -m xsample.workers.main`),
  one per job, each in a Windows Job Object (memory limit, killed if the engine dies).
- Feature modules never call ONNX Runtime directly; they go through `runtime/adapters.py`.
- **A backend being available never implies a model runs on it.** Only a passing probe
  (numerical match against NumPy/CPU, verified placement) sets `claims_model_support`. Vulkan
  has no runner and claims nothing.
- New job kinds go into `jobs/kinds.py` with a strict (`extra="forbid"`) params model and
  VRAM/RAM estimates. Only `public=True` kinds are accepted by `POST /api/jobs`. The audio job
  kinds are `public=False` and are submitted by the project routes only. Finished jobs are
  applied in `EngineState._on_job_finished`.
- Long operations report progress and check `ctx.cancelled()` between bounded chunks.
- The UI holds no audio processing logic; the engine is the source of truth.
- **Non-destructive editing** (ADR-0006, ADR-0009):
  - source audio is never modified
  - positions are integer samples
  - the manifest changes only through `ProjectService.edit`
- **Analysis results** are sidecars in `analysis/results/<source>/<cache_key>.json`.
  - The cache key covers the PCM hash, analyzer version, schema version, params, and the
    model identities.
  - Bump `ANALYZER_VERSION` whenever results can change.
  - Corrections live in the manifest, never in the cache.
  - Never report unavailable recognition as a result; scores are not calibrated
    probabilities.
- **Models:**
  - The `PINNED` constants in the analysis modules are the trust root. Never verify against
    `registry.json`, and never against `runtime/model_manifest.json` alone (a test keeps the
    manifest equal to the pins).
  - Workers hash the bytes they load.
  - DirectML is reported only after a strict, profiled run and a CPU parity check.
  - Clips shorter than one 1500-frame chunk use the dynamic Beat This! export on CPU.
  - Torch, h5py/onnx and librosa/pumpp are only used by the export and reference tools, in
    isolated temporary venvs; TensorFlow is never needed.
- **CREMA** is experimental and opt-in (`chord_engine`, default `dsp`, CPU only).
  - The DSP recognizer is the fallback, and the result's `chord_recognizer` says which one ran.
  - Its decoding and key evidence were chosen on development data only. Never tune them on
    GuitarSet player 03 or Winterreise.
- **Tagger** thresholds, mapping and evidence sets come from fixed rules (`tools/eval_tagger.py`,
  ADR-0013).
  - Never tune them to evaluation data.
  - Never report a genre as detected, or a label as evaluated, without that evidence.
- **Evaluation datasets** live in `%LOCALAPPDATA%\X-Sample\eval-datasets` with manifests and
  licenses, never in Git. Fetch only small subsets, and only with approval. Report synthetic
  and real-audio accuracy separately.
- **References** (ADR-0031) are only read: named by a local path, measured in a worker, decoded in
  a scratch folder, never copied into a project, mixed into a song, uploaded or used for training.
  Comparisons are sidecars in `analysis/references/`; suggestions are ordinary undoable edits.
  A reference's vocal level is reported unavailable without its vocal stem, never estimated.
- **Performance and instruments** (ADR-0032, ADR-0033): the performance layer plays the
  written score by rule, never by random variation. Optional sampled instruments (sfizz +
  Salamander Grand Piano) are installed only by `tools/install_instruments.py` from approved
  archives, verified against the pins in `generation/instruments.py`, never required; a missing
  one is refused or falls back to the SoundFont with a note. Publishing with Salamander needs
  the CC-BY 3.0 credit to Alexander Holm.
- **Vocal-first arrangement** (ADR-0034): arrangements are takes made from the stored score.
  The written score (`part["written"]`) is never lost, and mode "instrumental" is the score as
  written. Phrase maps measured from audio are estimates: never claim word or syllable timing
  and never set `verified`. Mix dips are fixed and phrase-following, never compression.
  Indicators (`vocal_mix.masking`, `collisions`) locate competition; they are not a quality
  score. The owner's listening decides.
- **Recording** starts only from an explicit user action, and device listing opens no stream.
  WASAPI loopback entries must be the WASAPI host-API ones. Recordings never leave the machine
  (ADR-0010).
- **Missing capabilities are reported as missing.** A v1.0.0 core requirement is never
  relabelled optional to meet a date (`docs/V1_PLAN.md`).

## AMD RX 5700 XT compatibility

- **Backends:** ONNX Runtime DirectML EP (GPU); Vulkan via model-specific native runners
  (none yet); CPU EP (the mandatory reference). No CUDA or ROCm dependencies.
- **Package:** `onnxruntime-directml` only. Never install `onnxruntime` next to it; they share
  a module name (`xsample doctor` checks this).
- **DirectML sessions:**
  - `enable_mem_pattern=False` and sequential execution
  - strict runs set `session.disable_cpu_ep_fallback=1`
  - non-strict runs report fallback nodes from the profiler
- **Verification:**
  - ORT always lists the CPU EP, so placement is checked by profiling (`adapters.parse_profile`).
  - The adapter is verified through PDH GPU-memory counters mapped to DXGI LUIDs.
- **Memory:**
  - VRAM budget 6.5 GiB; one GPU job at a time.
  - Workers get 4 GiB RAM each and set `OPENBLAS_NUM_THREADS=4`.
- **Chunking:** choose chunk sizes from measured timings. WMI `AdapterRAM` is capped at 4 GiB,
  so use the registry or DXGI for VRAM.
- **Known DirectML gaps:** `Det` and `Unique` fall back to CPU.

## Privacy and approvals

- **No project data leaves the machine.** Audio, lyrics, recordings and metadata stay local
  unless the user explicitly approves that specific action.
- **The engine:** binds to `127.0.0.1`, requires the per-launch token, and validates Host and
  Origin. There is no telemetry.
- **External services:** cloud services and MCP servers (including the Abracadabrax Background
  Music Generator) are opt-in. Neither developers nor coding assistants call them without
  asking.
- **Models and datasets:**
  - Downloads require approval, one by one; nothing downloads silently.
  - `xsample models fetch` downloads only manifest-approved sources for ids named on the
    command line, after showing URL, size and license.
  - Building packages for a rebuild needs `--allow-build-downloads`.
  - Weights live in `%LOCALAPPDATA%\X-Sample\models`, never in Git.
- **Licenses:** respect model licenses and show them to users.
- **Voice features:** voice conversion requires the user to confirm rights and consent for the
  target voice.
- **Git:**
  - User audio, projects, backups (`*.xsbackup`), evaluation data and model files are
    git-ignored. Only small, license-cleared fixtures under `tests/fixtures/audio/` may be
    committed.
  - Backups never contain secrets (`.env*`, keys, certificates, credential files). Tokens are
    re-created, not restored.

## Coding standards

**Python (engine)**
- Use Python 3.12 via `uv` (`uv sync --locked`, `uv run …`). The `python` on PATH may be the
  Microsoft Store stub, so always use `uv run`.
- Run `ruff format`, `ruff check` and `mypy --strict` (over `src/xsample`).
- Type hints on all public functions.
- Audio is `numpy.float32` with shape `(channels, samples)`, batched as
  `(1, channels, samples)`, and the sample rate is always passed explicitly.
- Use `pathlib`, and handle spaces and non-ASCII characters in paths.
- Log with `logging`. Never log audio content, lyrics or tokens.
- Dependencies use bounded ranges, and `uv.lock` is updated deliberately.

**TypeScript (UI)**
- Strict TypeScript (`noUncheckedIndexedAccess`), ESLint `strictTypeChecked`, Prettier at
  100 columns.
- API types come from `src/api/schema.d.ts`, regenerated with `npm run gen:api`. Never edit
  it by hand.
- No inline scripts or styles in `index.html` (strict CSP).
- Tokens are handled only through `src/api/auth.ts` (URL fragment → sessionStorage).

**PowerShell (scripts)**
- Keep scripts compatible with Windows PowerShell 5.1, ASCII only, and safe to rerun.
- Use `Get-NativeOutput` for native commands whose stderr is ignored.
- **Run pytest from `engine/`.** From the repository root pytest finds no config and loses the
  `not gpu and not hardware` filter, so the hardware tests record from real devices. Scripts
  also pass `-m` explicitly.
- **Gate tools run through `xsample gate run <pytest|mypy|ruff>`.** Windows Application
  Control has intermittently blocked console-script launchers generated at install time
  (`pytest.exe`, `mypy.exe`, `xsample.exe`; os error 4551) in fresh virtual environments. The
  runner prefers `python -m <tool>`, chosen by a probe *before* the real run. The real run
  happens once and its exit code is passed through unchanged: type errors and test failures
  stay exit 1, a general failure is never retried another way, and a blocked launcher is
  reported as exit 126. Options such as `--cwd` go before the tool name. Tests:
  `tests/test_gate.py`, `tests/test_scripts_exit_codes.py`.

**Line endings**
- `.gitattributes` checks out LF everywhere. Git for Windows defaults to
  `core.autocrlf=true`; without the attributes, a fresh clone is CRLF and `npm run check`
  fails.

**General**
- Comments explain *why*, not *what*. New architectural choices get an ADR.
- Commit and push only with the owner's approval.
- Use the owner's Git identity. No AI co-author lines or promotional trailers.
- Never rewrite history, force-push, merge into `main` or move tags without explicit approval.

## Commands

```powershell
# Engine (from engine/)
uv sync --locked
uv run pytest                        # unit + integration (GPU and hardware tests excluded)
uv run pytest -m gpu                 # DirectML verification; set XSAMPLE_EXPECT_GPU on other GPUs
uv run pytest -m hardware            # opt-in: real mic + loopback (plays a quiet tone)
uv run pytest -m generation          # opt-in: real generation with the installed runtimes
uv run python tools/install_generation.py   # report (or --install) generation runtimes/models
uv run ruff check . ; uv run ruff format --check . ; uv run mypy
uv run python -m xsample.cli doctor  # read-only environment check
uv run python -m xsample.cli smoke   # throwaway engine, end-to-end checks
uv run python -m xsample.cli models status|install|fetch|rebuild
uv run python -m xsample.cli backup create|verify|restore
uv run python -m xsample.cli gate run --cwd . pytest -- -q   # see the rule above

# UI (from ui/)
npm ci ; npm run check ; npm run gen:api ; npm run build
npx playwright install chromium      # once
npm run test:e2e                     # builds the UI, starts an engine on :8766, runs Playwright
```

## Definition of done

A change is done when all of these pass:
- engine pytest
- `-m gpu` on the reference profile
- ruff and mypy
- `npm run check`
- `npm run test:e2e`

Also:
- **Network:** tests never use the network. `netguard` blocks non-loopback sockets, and
  Playwright aborts non-local requests.
- **Generation (ADR-0025):** model files are verified against `generation/runtime.PINNED`;
  inference runs only in children of a worker process; a take becomes project content only
  when the user accepts it. A capability is reported available only with its runtime and
  verified files, and results are described by measurements, never as heard. `ace-lm` on
  Vulkan runs with `--no-fa`, its text is checked, and it falls back to CPU.
- **Research models:** HTDemucs is registered only when `XSAMPLE_RESEARCH_MODELS=1` is set and
  only for the `research_eval` purpose; `uv run pytest -m research` needs the export installed
  locally (`tools/export_htdemucs.py`, `tools/install_htdemucs.py`). It is never a product
  model and its stems are never publishable (`docs/SEPARATION_EVAL_PROTOCOL.md`).
- **Research separation of your own recordings:** `uv run python tools/research_separation.py
  run MIX.wav [--ref drums=D.wav ...] [--backend directml] [--resample]`, then `... listen
  RUN_DIR`. Runs go to `<data dir>/research/<run>/` (never into a project), every stem is
  named `research-only.*` and recorded in `research/ledger.jsonl`, and the import step refuses
  a file on that list (`separation/research.py`). Without `--ref` the report holds performance
  and levels only: it makes no accuracy statement. The API still offers no `research_eval`
  purpose and the model stays unavailable for `local_edit` and `publishing`.
- **Cancellation latency:** a job kind may declare how long it can go between two cancellation
  checks (`JobKind.cancel_latency_s`; a separator's `SeparatorInfo.cancel_latency_s`). A
  cancelled job is force-killed after `cancel_grace_s` plus that value, not before.
- **Request timing (development and tests only):** `xsample serve --timing-log FILE` writes one
  JSON line per request (route template, status, duration, project-lock wait, named phases) and
  one per long lock hold. The e2e engines write `ui/timing-logs/engine-<port>.jsonl`; the
  previous run is kept as `.prev`. When an e2e step times out, read the lines around its time
  before anything else. Never raise a test timeout to make such a failure go away.
- **GPU tests** run strict, verify placement and the physical adapter, compare against NumPy
  and CPU, and record metrics to `engine/test-reports/`.
- **Long audio** is chunked: memory must not grow with duration (10-minute tests on CPU and
  DirectML).
- **Hardware recording** passes only if it was actually run (`-m hardware`). Recorded test
  audio is deleted.
