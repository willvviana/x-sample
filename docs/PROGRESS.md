# Development progress record

Working record for the autonomous stretch toward v1.0.0 (target 2027-01-31). It is not an approved
checkpoint (`docs/CHECKPOINTS.md` rows need the owner). Update it with every milestone commit.

## Current state

- Branch: `dev/v0.2.0`. Last pushed milestone: **command interpreter** (`e65844e`). Committed locally, **not pushed** (no connection to GitHub on 2026-11-13): **release sheets** (`a922cda`). Open: two unexplained e2e stalls (see the gate sections).
- `main` and tags untouched (only `v0.1.0` exists).
- **24-hour sprint** (owner directive): started 2026-11-12 08:10 local, deadline 2026-11-13 08:10.
  Order: S4k, S4i, S4j, open issues; genuine separation (only with locally available licensed
  weights; no downloads); studio features; release readiness. Time is recorded only for active sessions.

## Milestones

| Milestone | Commit | Summary |
|---|---|---|
| S4a-S4c | e51cd08, fccf582 and earlier | Separation job following, panel, grouped stem tracks, atomic placement |
| S4d | 541084c | Placeholders for unusable stems, bounded waveform loading, playback blocked on unusable audio |
| S4e | d78bcb9 | Cancellable preview preparation; verification that stem groups play as the engine's sample-exact mix |
| S4f | 28adbf8 | Mute/solo/gain controls, ordered change queue, preview clipping report (`docs/SEPARATION_S4F_PLAN.md`) |
| S4g | 0aa3875 | Provenance and license badges + details drawer per stem (`docs/SEPARATION_S4G_PLAN.md`) |
| S4h | 4ca9d13 | Stem Remove (refused with usage while in use, manifest only) and Verify (`docs/SEPARATION_S4H_PLAN.md`) |
| S4k | 93afbf6 | Linked clips (manifest format 5, ADR-0023): linked move, trim, split, unlink (`docs/SEPARATION_S4K_PLAN.md`) |
| S4i, S4j | 604d4d9 | Export publishing check, export clipping warning, preview limit notice (`docs/SEPARATION_S4IJ_PLAN.md`) |
| Undo/redo | f187b3f | Undo and redo of every edit kind, kept across save and reopen (ADR-0024) |
| Command interpreter | e65844e | Rule-based grammar (no language model), typed tools, one-edit execution, refusals with reasons |

## S4e (as built, pushed)

- UI: Play becomes "Preparing... (cancel)" while the engine renders the preview. A second click,
  Stop, moving the playhead or leaving the project aborts the request (`AbortSignal` on
  `client.renderMix`); a stale preview never starts and never reports an error.
- Tests: `engine/tests/test_stem_sync.py` (stems sum to the parent within 1e-6, window mid-clip
  matches the parent, muted/solo-excluded stem absent, same mix after reopen) and
  `ui/tests/e2e/separation-sync.spec.ts` (the preview the page receives equals the engine's render of
  the parent within 1 LSB from the playhead sample; selection range; abort on second click and on
  playhead move; pause returns the playhead). Mutation checks: not aborting fails both abort tests;
  changing a stem gain fails the sum test.
- Not done: latency measurements at 2/8/16 stems and a clipped-sample header (see
  `docs/SEPARATION_S4E_PLAN.md`, open questions); the browser's real audio output is not asserted.
- Mid/side test double only: there is still no genuine separation model.

## S4f results

pytest 579, gpu 11, ruff/mypy, npm check, e2e 180, separation x3 246, smoke -Full: all pass.
Gate run 1 failed 6 e2e: my `lane-label-*` test id matched the `lane-` selector of existing tests (fixed, renamed `track-label-*`).
Mute wins over solo (engine rule, documented, not changed). Engine render 16 tracks/120 s: 0.29 s.

## Open items carried forward

- Earlier unexplained Playwright failures (probably overlapping gate runs; not proven).
- Browser/HTTP/cold-cache latency not measured; export-time clipping warning absent.
- No real-model audio-quality verification (only the mid/side test double).

## Blockers and decisions needed

- Genuine separation and music generation need model downloads: not done; evaluation proposal pending.
- Unexplained single 5 s import timeout (cold worker start) is documented in `SEPARATION_S4D_PLAN.md`.

## Next action

S4k engine (linked editing, `docs/SEPARATION_S4_PLAN.md` §6), then S4i, S4j.

## Undo and redo (ADR-0024, as built)

- Engine: `project/undo.py`; `ProjectService.edit` records the editable state (name, tracks, clips,
  samples, analysis corrections) before each change; `POST /api/project/undo|redo`; `ProjectView.undo`.
  Stacks (100 steps, fader moves of one track merged) are kept in `project.json.undo`, tied to the
  manifest revision; a missing or stale file means empty stacks. Sources and files are never touched.
- UI: Undo and Redo buttons next to Play; the step is the button's tooltip.
- Tests: `engine/tests/test_undo.py` (24: every edit kind undone and redone with identical state and
  bit-identical mix, order, redo cleared by a new edit, merging, bound, reopen, stale files, a step
  that needs a removed source refused and dropped, API); `ui/tests/e2e/separation-undo.spec.ts` (2).
- Not built: named project versions; keyboard shortcuts; undo of source removal.

## Command interpreter (ADR-0015 first slice, as built)

- Engine: `assistant/grammar.py` (deterministic grammar, no language model) and
  `assistant/tools.py` (typed tool registry, one-edit executor, report read back from the project);
  routes `GET /api/assistant`, `POST /api/assistant/plan` (read-only), `POST /api/assistant/run`.
- Understands: mute, solo, gain in dB (absolute and relative), add, rename and remove tracks; split,
  trim, move, remove and unlink the selected clip (linked clips follow); undo and redo; several
  commands in one request. Names are resolved against the project; an ambiguous or missing target
  gets a question, never a guess.
- Not built and said so with the reason: generation, genre change, vocal and lyric editing, real
  separation, tempo, key, effects, instruments, export, analysis and import from a command. A
  request with one impossible part plans nothing.
- A run is one `ProjectService.edit` (all or nothing) and one undo step. A refused step rolls the
  whole plan back and the report says which step and why.
- UI: "Commands" panel: Plan shows the steps, Run executes them, the report lists what the project
  now says.
- Tests: `engine/tests/test_assistant.py` (30), `ui/tests/e2e/separation-assistant.spec.ts` (3).
- Not built from ADR-0015: language-model interpreter, job tools (analysis, separation, export),
  evaluator (ADR-0017), refinement loop, stored conversation history.

## Release sheets (requirement 14 first slice, as built)

- Engine: `project/release.py`; `POST` and `GET /api/project/exports/{filename}/release`. A sheet is
  `exports/<file>.release.json`: user metadata (title, artist, single or album track, track number,
  year, genre, ISRC, notes), the file hash, size, duration and level, the sources the export
  contained (recorded at export time in the export record), the model behind each stem and the
  model-license verdict (`blocked`, `no_model_license_blocker` or `unknown`).
- It never declares a release cleared: the user's rights statement is recorded as a statement, an
  export whose contents are unknown is `unknown`, and a disclaimer is part of every sheet.
- Nothing is uploaded; there is no YouTube integration. No manifest change.
- UI: "Release sheet" on each exported file. Tests: `engine/tests/test_release.py` (4) and one e2e
  case in `separation-export.spec.ts`.
- Not built: albums as stored objects (track order across files), cover art, video, upload.

## Checkpoint 2026-11-12 (session stopped at the usage limit)

- Pushed: S4k `93afbf6`, S4i/S4j `604d4d9`, undo/redo `f187b3f`, command interpreter `e65844e`.
- NOT committed, in the working tree only, not gated: release sheets (engine, UI, tests, the
  section above) and `engine/tools/bench_preview_http.py`. Targeted engine tests passed
  (`test_release.py` 4); the new e2e case, the full gate and the clean clone were not run.
- HTTP preview latency measured once (request to last byte, loopback, browser decode excluded):
  60 s with 2/8/16 tracks 0.08/0.12/0.17 s; 120 s 0.16/0.24/0.37 s; cold about the same.
- Next: run the release e2e case, full gate, clean clone, commit and push; then the final report.
- Resumed 2026-11-12 15:12 local: the release e2e case passed (`separation-export` 5 of 5).

## Release-sheet gate (2026-11-12) and one unexplained failure

- Gate on the staged tree: pytest 660, gpu 11, ruff, mypy, `npm run check`, e2e 210: pass.
- Separation x3, first run: **1 of 309 failed**, `separation.spec.ts` "a failed promotion is
  reported as such, not as success" (one of its three repeats). That spec and the code it drives
  are not changed by the release-sheet work.
- **Unexplained.** The gate script kept only the last 14 lines of output and the next Playwright
  run cleared the trace, so the failing assertion is not known. 40 isolated repeats of the test
  passed; a second full separation x3 run passed 309 of 309; smoke -Full passed. A pass on rerun is
  not an explanation: this stays open with the earlier unexplained Playwright failures. A slow cold
  worker start against the 5 s assertion window is a guess, not a finding.
- The gate script now keeps each step's full output and copies `test-results` on a failure, so the
  next occurrence leaves its trace.

## Release-sheet clean-clone gate (2026-11-13) and a second unexplained failure

- Offline clean clone (`migration-acceptance.ps1 -Offline -Gpu require`, staged patch over
  `e65844e`), run sequentially, free memory never below 9.6 GiB of 23.9 GiB.
- **Run 1 failed: 1 of 210 e2e.** `separation-mixer.spec.ts:223` "Play waits for a change that is
  still on its way", in its setup helper: the stem group did not appear within 5 s of "place
  stems". Everything else in the run passed.
- Trace (kept this time): `POST /api/project/placements` had no response for the whole 5 s and a
  `GET /api/project` sent 0.6 s later also hung, while `GET /api/jobs` kept answering in about
  6 ms. The page snapshot at failure shows the stems placed (revision 4), so the request finished
  just after the timeout. The placement path has no retry or sleep.
- **Unexplained.** What stalled inside the request is not known: the engine logs no per-request
  timing. The machine had booted three minutes earlier; that it mattered is a guess.
- Run 2, same tree: passed (pytest 652 + 8 skipped without models, gpu 8 + 3 skipped, ruff, mypy,
  `npm run check`, e2e 210, M1 to M11 with M3/M8 skipped as always without a state backup).
- A pass on rerun explains nothing. Open, with `separation.spec.ts:210` from 2026-11-12: both are
  a stem promotion or placement step exceeding a 5 s assertion; neither test nor the code they
  drive is changed by the release-sheet work.
- Proposed next step (not done): log request duration and time spent waiting for the project lock
  in the engine under e2e, so the next occurrence says where the 5 s went.

## Request timing and separation-evaluation preparation (2026-11-13)

- **Push still pending:** `a922cda` and `b204dcc` are local only. The machine had IPv6 only
  (the Wi-Fi adapter had a self-assigned IPv4 address) and GitHub has no IPv6.
- **Request timing (`xsample.timing`, development and tests only):** `--timing-log FILE` writes
  one JSON line per request (route template, status, duration, project-lock wait, phases of
  placement and manifest save) and one per lock hold of 250 ms or more. Off by default; no path,
  query, token or body is logged. The e2e engines write `ui/timing-logs/`. No test timeout was
  changed. Tests: `engine/tests/test_timing.py` (4).
- **Gate with it on the working tree:** pytest 664, gpu 11, mypy, `npm run check`, e2e 210,
  separation x3 309 of 309: pass. Ruff passes. The 9 metric tests below were added after this
  run and pass on their own.
- **The stall did not recur**, so it is still unexplained. In 21,916 timed requests on the
  separation engine the slowest was 284 ms, the slowest placement 46 ms and the longest lock
  wait 18 ms. One observation, not a cause: the manifest write (with fsync) is usually about
  2 ms but reached 46 to 179 ms a few times. The next 5 s stall will have its line in the log.
- **HTDemucs research-only evaluation prepared:** `docs/SEPARATION_EVAL_PROTOCOL.md` (licenses
  re-read, exact assets and sizes, BabySlakh protocol). Nothing downloaded; approval pending.
  Publishing stays blocked for these stems.
- **Metrics ready for it:** `xsample.separation.metrics` (SDR, SI-SDR, windowed median, lag),
  `engine/tests/test_separation_metrics.py` (9).
- **Clean offline clone of this change (staged patch over `b204dcc`): passed on the first run**
  (pytest 665 + 8 skipped without models, gpu 8 + 3 skipped, ruff, mypy, `npm run check`,
  e2e 210, M1 to M11 with M3/M8 skipped without a state backup).
- **Owner decision 2026-11-13:** assets A1 to A3 approved; HTDemucs authorized for research-only
  local evaluation, with no publishing or distribution of derived outputs
  (`docs/SEPARATION_EVAL_PROTOCOL.md`).

## HTDemucs research-only evaluation (2026-11-13)

- Pushed before it: `72796fc` (request timing, metrics, protocol); `origin/dev/v0.2.0` = HEAD.
- Assets verified and fetched: checkpoint (SHA-256 prefix in its name), hash-locked export venv
  (38 packages, deleted after the export), BabySlakh with stems (MD5 from Zenodo). Outside Git.
- Built: `separation/htdemucs.py` (research-only separator, pinned ONNX, NumPy STFT, DirectML
  only after a strict profiled parity check, CPU fallback with the reason), adapter options
  (memory pattern, CPU arena, session config), `tools/export_htdemucs.py`,
  `tools/install_htdemucs.py`, `tools/eval_htdemucs.py`, `tests/test_htdemucs.py` (7 always,
  4 with `-m research`).
- Results and limitations: `docs/EVALUATION.md`. In short: CPU matches PyTorch (≥ 70 dB) at
  0.47× real time in 2.7 GiB; DirectML is wrong with graph fusion and correct without it
  (0.125×, 2.5 GiB VRAM); BabySlakh quality set SDR median drums 10.7, bass 4.8, other 9.2 dB
  (16 kHz MIDI renders, no vocals: not real-recording evidence); the zero-lag criterion is not
  met on 7 of 14 bass stems (1 to 3 samples).
- The model is not a product model: registered only with `XSAMPLE_RESEARCH_MODELS=1`, allowed
  only for `research_eval`, refused for `local_edit` and `publishing`.
- Gate: working tree pytest 680, gpu 12, research 4, ruff, mypy, `npm run check`, e2e 210; clean
  offline clone of the staged tree passed (its first run was cut off by the session ending and
  was rerun). Committed as `155c01a` with the owner's approval.

## Real-recording workflow, lag and cancellation follow-up, first editing test (2026-11-14)

- Built: `tools/research_separation.py` (`run`, `listen`),
  `separation/research.py` (ledger), the import refusal for research stems,
  `cancel_latency_s` for job kinds and separators, `tests/test_research_outputs.py`
  (6 always, 1 with `-m research`).
- Bass lag: investigated on development tracks 1 to 5 and synthetic signals only. No delay in
  the pipeline (bass alone and the stem sum are at lag 0); the 1 to 3 sample figures come from
  the bass estimate's low-frequency error under a nearly flat correlation peak. The criterion
  stays failed as written. Details: `docs/EVALUATION.md`.
- Cancellation: the 3 s grace period was shorter than a CPU segment (up to 3.5 s) and the
  first DirectML segment (6.7 s). HTDemucs now declares 12 s; cooperative cancellation passes
  with the tests' 1 s grace period.
- First real-recording editing test (one 51 s MP3, through the built UI): import, waveform,
  playback clock, split, trim, move, slice, gain, mute, solo, undo/redo, persistence and
  export all matched an independently computed result. Nobody listened. The usability and
  quality problems found are listed in `docs/EVALUATION.md`; none was fixed.
- Gate: working tree pytest 686, gpu 12, research 5, ruff, mypy, `npm run check`, e2e 210, all
  passed. Clean offline clone of the staged tree, first run: pytest 678 passed (12 skipped),
  gpu 8 passed (4 skipped), e2e **1 failed of 210**. Second run of the same patch, nothing
  changed: all passed, e2e 210.
- **Third unexplained e2e failure (not resolved by the passing rerun).**
  `dashboard.spec.ts:42` ("UI is served with a strict content security policy") failed with
  `apiRequestContext.get: connect ETIMEDOUT 127.0.0.1:8766` after 310 ms. The engine's timing
  log shows it idle and no request arriving (a 0.94 s gap between the previous test's 403 and
  the next test), so the connection was refused below the application. No test timeout was
  raised and no test was changed. Log, memory log, Playwright results and timing logs are kept
  outside Git in `%LOCALAPPDATA%\X-Sample\evaluations\e2e-failures\2026-11-14-dashboard-csp-etimedout`.
  Whether it is related to the two earlier stalls (`separation-mixer.spec.ts:223`,
  `separation.spec.ts:210`) is not known.
- Still open: the three unexplained e2e failures; real recordings with reference stems;
  listening.

## Hybrid studio milestone, phase 1: usable local interface (2026-11-14)

- Five pages in one top bar: Create, Sample, Editor (the former Project tab), Library, System.
  Dark theme in the style of the owner's ECOA project; no ECOA code or asset was copied and
  ECOA was not modified. Details and the list of what is unavailable: `docs/STUDIO_UI.md`.
- Editor fixes for problems found in the first real-recording test: Pause now pauses (Stop
  returns to the start point), Loop, listening volume, "Export mix" for the whole timeline,
  a Move tool (drag a clip along its track, 0.1 s snapping), keyboard shortcuts, a favicon.
  Not fixed: fades, per-clip gain, limiter, undo merging, whole-preview download, polling rate.
- Engine: `GET /api/project/sources/{id}/render` (a source by itself, for the Sample page);
  the project list no longer shows a project twice when the recent list and the folder scan
  spell its path differently (found by the new Library test).
- Create collects a brief only. Generate is disabled and says why: no generative model is
  installed. Nothing is generated or simulated. HTDemucs stays research-only and is not
  reachable from any page.
- Test changed on purpose: `separation-sync.spec.ts` "pausing returns the playhead to where
  playback started" described the old behaviour; it now checks that Stop returns to the start
  and Pause keeps the position.
- Working-tree gate: pytest 687, gpu 12, research 5, ruff, mypy, `npm run check` passed.
  e2e (220 tests) was run three times on this tree; each run had one failure, a different
  test each time, none repeated:
  1. `studio.spec.ts` Library test: a real defect (the editor was shown before the newly
     opened project had arrived, so the analysis panel asked for the previous project's
     source, 404). Fixed; the Library now waits for the opened project.
  2. `separation-groups.spec.ts:307`: the engine's timing log shows one `manifest.write` of
     **6,163 ms** inside `POST /project/placements` (normally under 1 ms); the project lock was
     held 6.3 s and the test's 5 s wait ran out. This locates one stall for the first time: the
     manifest file write itself, below the application. Why the write stalled is not known.
  3. `separation-groups.spec.ts:683`: `page.goto` failed with `net::ERR_NO_BUFFER_SPACE` on
     127.0.0.1. Sockets measured during a later run: about 300 in total, 150 to 230 of them
     to the two test engines, most in TIME_WAIT, against 16,384 dynamic ports, so port
     exhaustion is not shown. Cause not known; it resembles the earlier `ETIMEDOUT`.
  No timeout was raised and no test was weakened. Evidence (logs, traces, timing logs) is in
  `%LOCALAPPDATA%\X-Sample\evaluations\e2e-failures\`. These add to the three earlier
  unexplained failures; loopback connects and file writes on this machine fail or stall about
  once per full e2e run.
- Clean offline clone of the staged change set (on `cd65090`): pytest 679 passed (12 skipped),
  gpu 8 passed (4 skipped), ruff, mypy, `npm run check`, e2e **220 passed**, first run.
- Real-recording run through the built studio UI (the 51 s MP3 of the first editing test,
  dedicated engine, automated; nobody listened): import on the Sample page 4.4 s, waveform
  drawn, the source rendered and played by the browser (9.8 MB preview), Library lists it;
  in the Editor playback advanced 3.14 s in 3.06 s of wall time plus click latency, Pause
  held 13.342 s and Play asked the engine for a preview from sample 640,422 (13.342 s); S
  split at 25.502 s; the Move tool dragged the second clip to 35.700 s (on the 0.1 s grid);
  "Export mix" wrote a 61.198 s 24-bit WAV (ffprobe), with the 2 clipped samples reported;
  two Ctrl+Z restored one clip. No console error, no non-local request, original SHA-256
  unchanged. Report, screenshots and the export are in
  `%LOCALAPPDATA%\X-Sample\evaluations\2026-11-14-studio-ui`, not in Git.

## AI music studio sprint: local generation (2026-11-15)

- Create's capabilities now run locally (ADR-0025, `docs/GENERATION.md`): music from a
  description, instrument stems, sung vocals, lyrics, genre transformation and reference
  conditioning with ACE-Step 1.5 (acestep.cpp, Vulkan on the RX 5700 XT, CPU fallback), and
  instrument parts from a rule-based arranger rendered with FluidSynth. Models: 8.2 GB,
  MIT, pinned by SHA-256. Stem separation remains blocked on licensing; a conversational
  language model was not integrated (fixed intent parser, labelled).
- One fidelity slider; measured on the real recording to move the result monotonically
  (40 % / 80 % / 100 %: loudness-contour similarity 0.66 / 0.79 / 0.90, harmony 0.16 / 0.58 /
  0.76).
- Takes: generated audio is previewed, compared, accepted onto its own track (origin
  `generated`, provenance kept, manifest format 6), regenerated or discarded.
- Real-audio acceptance run on `enhanced storm.mp3`: every step passed except separation
  (blocked). Nobody listened; results are signal measurements. Weak points found by the
  tagger: the ACE-Step "piano" stem reads as organ, the lead vocal reads closer to speech.
  Lyrics ran on CPU because the language model's Vulkan output failed its check.
- Tests changed on purpose: the format-version assertions (5 to 6) in `test_stems.py`,
  `test_placement.py`, `test_linked_editing.py`; the refusal texts in `test_assistant.py`
  and `separation-assistant.spec.ts`, which described "generation is not built".
- Found and fixed while testing: `take_dir` accepted any run id (a caller removing the
  folder could have been pointed at the project root; the routes already validated ids);
  the intent parser read "make the piano track louder" as "add piano".
- Not done: pan, fades, effects, VRAM/RAM peaks of generation, listening review, the
  download path of `tools/install_generation.py` (its report mode was run; the files on this
  machine were installed by hand with the same URLs and checksums).
- Also found and fixed: closing a project left the editor's panels mounted until the next
  project poll, so one of their polls could ask about the closed project (409 in the
  console; this failed `workspace.spec.ts:54` once). The panels are now unmounted while the
  project closes.
- Working-tree gate (2026-11-15): pytest 746, gpu 12, research 5, generation 4 (real
  inference), ruff, mypy, `npm run check`, e2e 224 passed in one run (the run before the
  close fix had the one failure above). No clean-clone run was made for this change set.

## First release candidate: "Quiet Hours" v1 (2026-11-15)

- Requirements and state: `docs/FIRST_RELEASE.md`. Package (outside Git):
  `%USERPROFILE%\Documents\X-Sample\releases\first-single\`. Status: awaiting the owner's
  listening approval; commercial publication blocked on two flagged rights items.
- New in the repository: `audio/mastering.py` (EBU R 128 loudness and true peak through
  FFmpeg, clipping, silence, stereo and spectral balance, click candidates, boundary checks,
  a gain-plus-limiter master that lowers the target rather than limit more than allowed),
  controller events in `generation/midi.py` (pedal, expression, pan, reverb send),
  `tools/produce_release.py` (score to stems, project, export, master, copies, reports).
- The composition's score and all audio stay in the release folder, not in Git.
- Proof of concept (12 bars) first, then the full piece; one revision from measurements
  (loudness range 13.6 to 10.9 LU). ACE-Step made one stereo comparison mix.
- Not done: pan and effects in the Editor, a compose route or UI, listening.

## v0.3.0 phase 1: Structured Composition from Create (2026-11-15)

State and plan: `docs/V030.md`. Decision: ADR-0026. Evidence: `docs/GENERATION.md`,
"Structured Composition". Engine pytest 808 passed; `pytest -m generation
tests/test_composition_models.py` 2 passed; ruff, mypy clean; `npm run check` clean;
`npm run test:e2e` 225 passed. `-m gpu` was not rerun (no change touches inference).

## v0.3.0 phase 2: mixing in the Editor (2026-11-16)

ADR-0027, manifest format 7. State and Test A evidence: `docs/V030.md`. Engine pytest 826
passed (18 new in `tests/test_effects.py`); ruff, mypy clean; `npm run check` clean;
`npm run test:e2e` 226 passed.
`-m gpu` was not rerun (no change touches inference).
