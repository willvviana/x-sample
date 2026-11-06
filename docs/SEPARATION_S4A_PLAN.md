# S4a: typed client and separation-job progress (first UI milestone)

Status: **implemented** (this file records the plan as built, including where it differs from the
first proposal). Scope is the data layer and one small, visible status surface; the separation panel
(S4b) and everything after stay out. No dependency, model or Windows change was needed, and nothing
in the engine changed.

## 1. Goal

Give the UI one correct way to talk to the S3/S4-1 routes and to follow a separation to its real end,
so every later milestone builds on it:

- typed methods for the separation and placement routes, using only generated types;
- a job-following hook whose notion of "finished" is the engine's `complete` **and** a terminal
  `phase`, never `state`;
- a compact status area in the Editor header that shows the `phase` text, so the behavior can be
  tested end to end before any panel exists. S4b renders the same component inside its panel.

## 2. Files

| File | Change |
|---|---|
| `ui/src/api/client.ts` | Type aliases from `schema.d.ts` (`SeparationModelList`, `SeparationModel`, `SeparationJob`, `SeparateRequest`, `StemList`, `Stem`, `PlacementResult`, `PlacementItem`) and methods: `separationModels()`, `startSeparation(sourceId, body)`, `separationJob(id)`, `stems({sourceId?, verify?})`, `removeStem(id)`, `placeSources(items, at)`. No hand-written response shapes; `schema.d.ts` is not edited. |
| `ui/src/separation/phase.ts` (new) | Pure functions, no React, no I/O: `isTerminal`, `canCancel`, `isCancelling`, `advance` (the phase and progress never go backwards, a terminal outcome is final), `progressPercent`, `nextPollDelay`, `redactPaths`, `phaseText`, `phaseTone`. |
| `ui/src/separation/useSeparation.ts` (new) | Hook `useSeparation(client, projectId, jobs, onPromoted)`. Details in section 3. |
| `ui/src/separation/SeparationStatus.tsx` (new) | The status area: text, progress bar while processing, Cancel, Dismiss, model note, connection note, action error. |
| `ui/src/workspace/Workspace.tsx` | Mounts the hook and renders `SeparationStatus` in the project bar. |
| `ui/src/styles.css` | `.separation-status` styles. |
| `ui/playwright.config.ts` | Three Playwright projects (section 5). |
| `ui/tests/e2e/fixtures.ts` | The network-isolation guard allows the origin of the project's own `baseURL`. |
| `ui/tests/e2e/separation.spec.ts` (new) | End-to-end tests against the isolated engine. |
| `ui/tests/e2e/workspace.spec.ts` | One test: the default engine hides the test separators. |
| `ui/tests/unit/phase.spec.ts` (new) | Node-only tests of `phase.ts` through Playwright's runner (there is no vitest and no new dependency). |

## 3. Behavior rules

1. The status says what the engine says. `processing`: the engine's message and percent (queued:
   "Waiting to start…", cancelling: "Cancelling…"); `promotion_pending`: "Processing finished. Adding the
   stems to the project…"; `promoted`: "Stems added to the project (N added[, M already there])";
   `discarded`, `promotion_failed` and `failed`: the engine's reason; `cancelled`: "Cancelled. The
   project is unchanged."
2. The workflow is finished only when the engine reports `complete` and the phase is terminal
   (promoted, discarded, failed, cancelled, promotion_failed). `state: succeeded` with
   `promotion_pending` is incomplete and keeps polling (250 ms).
3. The text never says "vocals", "drums" or "instruments"; for a test double the model note comes
   from the engine ("does not separate vocals or instruments").
4. Filesystem paths are redacted (`[path]`) from every engine text before display.
5. Cancel is offered while the job is queued or running and no cancel was sent; one cancel request
   per user action (a ref guard sits behind the hidden button). Dismiss exists only after a terminal
   outcome, or when the engine no longer knows the job.
6. Polling exists only for a tracked, non-terminal job: an idle editor makes no separation request.
   Each poll loop belongs to one effect; unmounting, dismissing, replacing the job or opening a
   different project stops it, and a late response from a stopped loop is dropped.
7. While no project is open the job keeps being followed, so reopening the same project reports what
   happened (for example "discarded"). Another open project gets 404 for the job. A 404/401 on a job
   that was never seen drops it silently; after a snapshot was seen it shows "the engine no longer has
   this job" (engine restart, expired job). Other errors show "trying again" with backoff 1, 2, 4,
   then 5 s.
8. On `promoted` the project view is refreshed once per job id.

## 4. Job discovery and the short-job limitation (as built; S4b closes it)

S4a has no control that starts a separation, so the hook finds a job from the job list the workspace
already polls every 500 ms (`GET /api/jobs`): a `separate_audio` job that is active, or succeeded with
a promotion still pending; the newest wins.

**Limitation.** A job that is created, processed and promoted entirely between two list polls is
never seen as running, so the status area does not appear for it (its stems still arrive in the
project through the normal project refresh). With the development test doubles this is the normal
case; with a real model, runs take seconds to minutes and are found.

**S4b solution.** The panel that starts a separation calls `controller.track(jobId)` immediately
after `POST …/separate` returns the job id. The hook then follows that job from its first moment,
independent of the list, and discovery stays only as the fallback for another tab or a reload.

## 5. Playwright layout

- `chromium`: the default engine (port 8766, `--enable-test-tasks`, test separators **off**) runs
  every spec except `separation.spec.ts`.
- `separation`: an isolated engine (port 8767, its own data dir, started with the hidden
  `--enable-test-separators` switch) runs only `separation.spec.ts`.
- `unit`: pure logic, no browser and no engine traffic.

The `webServer` entries start in order; the second reuses the build of the first.

## 6. Tests

- Unit (25): terminal state for every phase, `advance`, cancellation, polling delays, texts, tones,
  path redaction; a succeeded job with a pending promotion is not finished.
- End to end on the isolated engine: model list, staged progress (processing, pending, promoted),
  idle editor makes no separation requests, single cancel request on a double click, failing model,
  failed promotion, forgotten job, network interruption and recovery, project closed mid-run then
  reopened ("discarded"), another project never shows the old job, reload adopts a running job, a
  late response after another project was opened is ignored, leaving the editor stops polling.
- **Real engine path with no response rewriting** (`real engine path without interception`): the
  engine's own list and snapshots drive discovery, progress, promotion and the terminal outcome, and
  every snapshot satisfies "complete only for a terminal phase".
- Response rewriting (`page.route`) lives only in `tests/e2e`; it is how the fast test doubles are
  held at an intermediate stage and how failures are injected. It cannot reach the shipped build.
- Default engine: `test_models_enabled` is false, the model list is empty, a start is refused.

## 7. Out of scope

Separation panel, model picker, stem groups, placement UI, waveforms, mute/solo, badges, export
verdict, linked editing, any engine change.
