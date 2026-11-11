# S4e: synchronized playback of stem groups (proposed, for review; nothing is implemented)

Baseline: S4d (this plan is written before its commit is pushed; it assumes the S4d behavior).
Status: **proposed**. The plan row in `docs/SEPARATION_S4_PLAN.md`: playback stays the
engine-rendered mix, so stems cannot drift; positions stay integer samples; the UI never converts to
seconds for edits; end-to-end check that a rendered preview of the stem group sums to the parent
within float tolerance (center + sides).

## 1. How playback works today (read from the code)

- `Workspace.togglePlay` asks `GET /project/render?start&end` for the **whole audible mix** of the
  range and hands the WAV bytes to `usePlayback`, which decodes them into one `AudioBuffer` and plays
  one `AudioBufferSourceNode`. There is exactly one audio clock, so tracks cannot drift against each
  other: every stem is summed by the engine, sample for sample, before the browser sees it.
- The engine (`audio/render.py`, `ops.mix_plan`) walks the plan in float32 blocks, adds each audible
  segment times its track gain, clips to [-1, 1] only when encoding the 16-bit preview, and refuses
  ranges above `preview_max_seconds` (120 s) with 422. Mute and solo are honoured in `mix_plan`; a
  missing or damaged stem is refused (S4d disables Play for that case).
- The playhead follows `AudioContext.currentTime - startedAt`; it is a display value derived from
  the audio clock, not a second timer.
- Stem alignment itself is already guaranteed at placement (S4c: same `timeline_start`, `source_in
  = 0`, full length); S4e adds no timing arithmetic.

## 2. What S4e should deliver (proposal)

S4e is mostly **verification plus small UI/engine-contract hardening**, not a new player:

1. **A numeric synchronization test (engine).** For the test double, `center + sides` of a run must
   reproduce the parent: render the group's stems through `mix_plan` (tracks of the group only, e.g.
   by muting the original) and compare with the parent's own render within a stated tolerance
   (float32 mix error, the stems already carry `resum_error_db`). Also assert sample-exact clip
   positions in the plan. This is an engine test only; no engine change expected.
2. **A browser test of what the user hears.** Capture the decoded buffer that `usePlayback` plays
   (the decoded WAV the page received) and compare it with the engine's render of the same range;
   check that stem-group playback of a range starting mid-clip (`start > clip start`) matches the
   engine's render and that the playhead starts at that sample. Real audio output is not asserted.
3. **Playback-position correctness.** Fix or confirm the following existing points rather than
   assuming them:
   - `livePlayhead` uses `elapsed * rate` rounded: the display is approximate by design; edits use the
     stored integer playhead. Add a test that stopping playback leaves the playhead where the user
     last set it, or at the stop position, deterministically.
   - Ranges above 120 s: today the UI clamps the end to start + 120 s and the 120 s limit is the
     engine's; S4j owns the message. S4e only verifies that a stem group longer than the limit plays
     the first window and does not stall.
4. **Latency and responsiveness.** Rendering is synchronous in a request: with many stems the time to
   first sound grows with segments × range. Measure on the reference PC (2, 8 and 16 stem tracks of
   60 s and 120 s) and record render time, response size (16-bit stereo ≈ 10 MB/min) and decode time.
   Decide from the numbers whether a loading state ("Preparing preview…", cancellable) is enough or
   whether a render job is needed (see section 4). Request abort on Pause/Stop is cheap to add with
   the `AbortController` support S4d put into the client.
5. **Mute/solo/gain consistency check (verification only).** Confirm a muted or solo-excluded stem is
   absent from the next preview and that S4f's controls only need to re-render, not new playback code.

## 3. Engine changes: none required for 1 to 3; possible for 4

- No manifest or API schema change is needed for the numeric checks.
- Candidate (only if the measurements justify it, needs approval): stream the preview in chunks
  (`StreamingResponse` with a RIFF header for the whole range) so the first block returns early. The
  Web Audio path would then need chunked decoding, which `decodeAudioData` does not support; this is
  a much larger change and is **not proposed** unless rendering exceeds a few seconds at 16 stems.
- Candidate (cheap): return `X-Preview-Clipped-Samples` from the preview so the UI can warn when
  summing several stems clips the 16-bit preview (export already reports `clipped_samples`). Relevant
  because playing the original together with its stems adds levels (S4c warning).

## 4. Latency and synchronization risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Many stems make the preview slow | One synchronous render per Play | Measure first (2.4); cancel on Stop; loading state |
| 16-bit preview clipping when stems plus original are both audible | Distortion that export would also show as `clipped_samples` | Warn from a clip count header (3); keep the S4c note |
| Playhead display drifts from the audible position by a frame | It is derived from `currentTime` | Documented as display only; edits use the integer playhead |
| Browser audio output latency (tens of ms) | Not visible in any engine render | Out of scope; the playhead is not a sample-accurate monitor |
| Stem damaged between render checks | Preview uses a cached hash (`cached=True`) | Export always re-hashes; S4h adds explicit Verify |
| Range above 120 s | 422 from the engine | Plays the first window; message is S4j |
| Resample/rate differences | Stems carry the project rate; the test double needs 44.1 kHz | Unchanged; real models later need their own rate handling |

## 5. Tests

- Engine (pytest): sum of the group's stems equals the parent within tolerance for the test double;
  render positions are sample-exact; a muted stem is absent; a stem refusal leaves nothing rendered.
- End to end (isolated engine): decoded preview of a stem group range equals the engine's render of
  the same range byte-for-byte after decoding; start mid-clip; stop leaves a defined playhead;
  request is aborted when Stop is pressed during rendering (held route); healthy and damaged cases
  keep the S4d behavior; repeat three times.
- Performance record (not a pass/fail test): render time and size for 2, 8 and 16 stem tracks, stored
  in the report, not in Git.

## 6. Open questions

1. Is the numeric sum check enough for S4e, or should the browser also check a decoded buffer against
   a reference (section 2.2)? (suggested: both; the second is cheap with the existing route hooks.)
2. Add the clipped-sample header and a UI warning now (small engine change), or leave it to S4i?
3. If measurements show seconds of render time at 16 stems, prefer a cancellable loading state first
   (UI only) and defer a render job to a later milestone? (suggested: yes.)

Nothing here changes the v0.2.0 musical accuracy thresholds, the support for the development PC, or
the 2027-01-31 v1.0.0 target.
