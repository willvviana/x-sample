# S4f: track mute, solo, gain and mixing controls (as built, awaiting review)

Baseline: `1604032` (S4e). Status: **implemented in the working tree, not committed**. No manifest
format change, no new dependency, no model, no Windows setting.

## Review of what already existed

- The manifest already stores `muted`, `solo` and `gain` per track (`gain` in [0, 4], validated by
  the model, `ops.update_track` and the API schema). `PATCH /project/tracks/{id}` is the only way to
  change them (through `ProjectService.edit`, so one revision per change, atomic save).
- `ops.mix_plan` is the single place that decides what is audible and at what gain. The preview
  route, the export route and the sample routes all build their plan from it (export without the
  stem-hash cache, preview with it). There is no second mixer in the page.
- The page had three plain controls per track: two checkboxes and a 0 to 2 range slider that sent a
  request only on pointer-up or key-up, with no readout, no state on the timeline and no protection
  against an older request overtaking a newer one or a preview being rendered before a change had
  reached the engine.

## The rules (as the engine implements them; pinned by tests, not changed by S4f)

- A track is audible when it is **not muted and (it is soloed or nothing is soloed)**.
- Several tracks may be soloed; all of them are audible.
- **Solo does not override mute.** A track that is both muted and soloed is silent, and it still
  counts as a solo, so the tracks that are not soloed stay silent too. The page says this ("mute
  wins over solo") whenever it applies. The task text asked to document "how solo overrides mute";
  the engine's behavior is the opposite, existing tests already relied on it, and changing it would
  silently change how saved projects sound, so it was documented as is. Changing it needs a decision.
- Gain is a linear factor in [0, 4] applied before summing (0 is silence and is accepted). The float
  sum is not limited; only the 16-bit preview and the 16-bit export clip at full scale, and both
  count samples beyond full scale the same way.

## What changed

Engine
- `render_preview()` returns the WAV, the float peak and the clipped-sample count; `preview_wav()`
  is unchanged for callers. `GET /project/render` sends `X-Preview-Clipped-Samples` and
  `X-Preview-Peak` (and exposes them to a cross-origin dev UI).
- Nothing in `mix_plan`, the manifest or the export path changed.

UI
- `workspace/mixer.ts` (pure): decibel/gain conversion, the audibility rule, a plain-language mix
  summary, and `MixQueue`. `workspace/useMixer.ts` wires it to the open project.
- `workspace/TracksPanel.tsx` replaces the inline list: per track Mute and Solo are toggle buttons
  with `aria-pressed` and names that include the track ("Mute Center"), the gain is a slider in
  decibels (-60 dB is silence, up to +12 dB; the engine accepts up to +12.04 dB) with a readout and
  `aria-valuetext`, and "0 dB" resets it. A status line summarizes the mix. Lane labels on the
  timeline show M and S badges.
- **Ordering.** `MixQueue` sends one change at a time in the order made and merges waiting changes
  of the same track (latest value wins), so dragging a slider sends a few requests, never two at
  once, and the engine always ends in the user's last state. A change is shown at once and kept
  shown until the polled project has reached the revision that contained it, so an older poll
  cannot flip a control back. Leaving the project closes its queue and drops what was not sent.
- **No stale preview.** Play first waits until every change has reached the engine, then renders.
  A change made while a preview is being prepared aborts it (S4e), and a change made while playing
  stops playback with a note, because the audio no longer matches the mix.
- **Clipping.** When a preview contains samples beyond full scale, the page says how many and the
  peak, and suggests lowering a gain. Nothing is limited or normalized automatically.

## Measured: render time and clipping (engine only; `engine/tools/bench_mix.py`)

Reference PC (Ryzen 7 3700X), every track its own float32 stereo 44.1 kHz file, files freshly
written (warm OS cache), best of three, render plus 16-bit encode, no HTTP and no browser decode:

| Tracks | 60 s | 120 s | Preview size (60 s / 120 s) |
|---|---|---|---|
| 2 | 0.058 s | 0.118 s | 10.6 MB / 21.2 MB |
| 8 | 0.091 s | 0.191 s | |
| 16 | 0.138 s | 0.287 s | |

Gain x4 on every track costs 5% more (0.145 s and 0.303 s at 16 tracks). Clipping is data-dependent:
the benchmark uses uncorrelated noise at about -26 dBFS RMS; 16 tracks at unity already reach a
peak of about 1.1 (2 to 7 clipped samples), and x4 clips about a million samples. Real stems that
sum back to the original do not add level, but the original played together with its stems does.

What this does and does not settle for S4e's open item: the engine's share of the 2/8/16-track
latency is measured and is small. **Not measured:** cold-cache reads, the HTTP transfer, the
browser's WAV decode and the time to first sound in a browser. The item stays open for those.

## Tests

- Engine `tests/test_mixer.py` (23): all 64 mute/solo states against the rule, plain cases, several
  solos, mute wins over solo, gain boundaries (0, 0.5, 1, 4 accepted and persisted across reopen;
  -0.01, 4.01, NaN, inf, -1 refused and nothing changes), linear scaling, no gain jump after
  mute/solo toggles, preview and export identical sample for sample for four mixer states (and the
  same clip count and peak), clipping reported and never above full scale in the encoded preview,
  headers, API validation (422), 20 rapid changes each making one ordered revision, mixer state
  through save/close/reopen and through backup/restore, and a change for another project's track
  refused.
- Unit `tests/unit/mixer.spec.ts` (10): dB conversion and limits, the rule for 64 combinations,
  summary wording, overlay, queue order/merge/idle/failure/close.
- End to end `tests/e2e/separation-mixer.spec.ts` (8, isolated engine): buttons, labels, summary and
  engine state; solo of two tracks; mute wins; silence when every audible track is muted; keyboard
  (Tab order, Space and Enter, arrow keys, Home and End, reset); rapid clicks and key repeats (never
  two requests at once, last value wins); Play waits for a held change and renders bytes equal to the
  engine's own render; a change cancels a preview being prepared and stops playback; the clipping
  warning appears and clears; a change queued for a project that was left is not sent; state and stem
  alignment survive reload and reopen.
- Mutation checks, each failing the matching tests: mute not honored by the engine, gain upper bound
  moved, Play not waiting for the queue, a mix change not stopping playback.

## Known limits

- A change queued in the short window before the page notices a replaced project (its view lags by
  one 800 ms poll) is sent to the new project; the engine refuses the unknown track id and the page
  shows its error. Track ids are random per project, so nothing is applied to the wrong track.
- The slider stops at +12 dB (x3.98); the engine's x4 is reachable only by API.
- No group-linked editing: each stem track is controlled on its own (S4k).
- Playback does not follow a mix change; it stops and must be started again.
- Real audio output, real-model stems and the quality of real separation are not tested: only the
  mid/side test double exists.

## Carried forward from S4e (not resolved by this change)

1. The earlier unexplained Playwright failures: one full run listed separation failures and one
   repeat run showed `separation-panel.spec.ts:465` failing; their error text was not seen. A
   probable cause is two gate scripts overlapping on ports 8766/8767; later full and repeated runs
   passed. Not proven.
2. 2-, 8- and 16-track latency: engine part measured (above); browser/HTTP part not.
3. Clipped-sample warning: implemented for the preview here; the export dialog already reports
   `clipped_samples`; a warning at export time is not added.
4. Audio quality with a real model: no model assets, nothing verified.

Nothing here changes the v0.2.0 musical accuracy thresholds, the support for the development PC, or
the 2027-01-31 v1.0.0 target.
