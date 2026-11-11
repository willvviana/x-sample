# S4d: multitrack waveforms and damaged-stem presentation (as built, awaiting review)

Baseline: `fccf582` (S4c). Status: **implemented in the working tree, not committed**. UI only: no
engine, manifest, model, dependency or Windows change. `schema.d.ts` is untouched. Approved decisions:
UI-focused (no engine change), Play disabled only when an *audible* clip uses an unusable source,
`ClipWave` extracted only if it clearly reduces duplication.

## What already existed

`ClipWave` already draws every clip (lane and folded overview) from `GET /project/sources/{id}/peaks`
for the visible columns, so stems share the time axis, zoom, scroll and playhead with all other
tracks. The project view carries `sources[].status` (`ok | needs_rebuild | missing_original |
damaged`); `GET /project/stems` carries `integrity {status, detail}` with the engine's wording; the
engine refuses to mix an audible clip whose media is missing/needs a rebuild or whose stem is
missing/damaged (`ops._segment`, `integrity.ensure_intact`).

## What changed

- **`workspace/health.ts` (pure).** Maps the engine's own states to what the timeline shows:
  `ok | missing | damaged | needs_rebuild`, with the engine's detail text when the stem listing
  describes the same state ("damaged (its size changed)"). A stem whose file is missing is `missing`;
  an imported original whose file is missing is *not* a problem (the engine still mixes its decoded
  media). Also: which clips are audible (mute and solo as the engine does) and which sources block
  playback. No new integrity states and no file checks in the UI.
- **Placeholders.** An unusable clip draws a hatched, labelled placeholder (Missing / Damaged /
  Rebuild needed, plus the engine's wording in lanes) with `role="img"` and an accessible name, in
  expanded lanes and in the folded overview. No peaks request is made for it, previously fetched
  peaks are not drawn, and the canvas is cleared. A request that fails for a source reported healthy
  shows "Waveform unavailable".
- **Group warning.** The group header shows "N of M stems have a problem: <name>: <state>" in both
  expanded and folded states.
- **`workspace/usePeaks.ts` + `peaksQueue.ts`.** One hook per clip: results are tied to the exact
  request (project, revision, source, range, columns); a result for another key is never returned;
  the request is aborted (`AbortController`, now accepted by `client.peaks`) when the inputs change or
  the clip unmounts; an aborted request never reports a failure. All waveform requests share a queue
  that runs at most **4** at once; waiting requests that become obsolete leave the queue without being
  sent. The canvas is wiped before each draw so pixels of another range are not shown while loading.
- **Playback.** Play is disabled, and the Space shortcut does nothing, while an audible clip uses a
  source the engine refuses to mix (missing or damaged audio; an original whose decoded media is
  gone). A status message (`role="status"`, referenced by `aria-describedby`) names the
  sources with the engine's wording and says to mute or remove the clips or re-run the separation.
  Muting the track, removing the clip, or having no clip for the damaged stem makes Play work again.
  Pause stays available while playing. Nothing is substituted for damaged media.
- **Stem listing refresh.** `useProjectStems` also re-reads when the sources' statuses change (file
  state can change without a new revision) and orders answers by (revision, read order).
- **Not extracted.** `ClipWave` stays in `Timeline.tsx`: it is already one component shared by lanes
  and overviews, so moving it would not remove duplication; the new logic lives in the hook, the
  queue and `health.ts`.

## Limits

- The cheap status misses a stem whose bytes changed but whose size did not. Play stays enabled and
  the engine refuses at render time; its message appears in the existing error banner (tested).
- **Waveform data is not audio.** The engine reports `needs_rebuild` both when the decoded media is
  gone and when only the peaks cache is gone. A stem's media *is* its stem file, and the status only
  reaches `needs_rebuild` after that file was found present and of the right size, so for a stem it
  means "peaks missing": the placeholder says "Rebuild needed", a note says playback is not affected,
  and Play stays enabled (tested: the engine really mixes it). For an imported original the view
  cannot tell, so the page asks the engine with a one-sample preview (`usePlayable`) and uses its
  answer: mixable means Play stays on; a refusal disables Play with the engine's own text. While that
  answer is pending Play stays enabled and the real Play asks the engine again.
- No retry button on a failed waveform request: it is retried when the zoom, range or revision changes.
- Status changes reach the page with the 500 ms project poll.
- Hash verification of all stems stays an on-demand action for S4h.

## Investigated: the one import timeout in `prepare`

A test once failed because an import had not produced its clip within 5 s (also in a later full run,
where the PC had slept for 6 minutes, which explains that one). The first one could not be reproduced
in more than 600 later tests and its cause is **not established**. Measured on this PC (a probe test,
not committed): on a freshly started engine the first imports take 0.8 s, 2.7 s or 3.7 s (the job
stays `queued` while its worker process starts), later ones about 0.5 s. A 5 s outlier is therefore
within reach of a slow worker start (cold disk cache, antivirus), but that is a plausible cause, not
a proven one. No product defect was found and no timeout or assertion was changed.

## Tests

- Unit `tests/unit/health.spec.ts`: state mapping, engine wording, audible clips with mute/solo,
  what blocks playback (unused, muted, solo-excluded, duplicate), queue limit and order, aborted
  waiting task, failing task.
- End to end `tests/e2e/separation-health.spec.ts` (isolated engine): waveforms of both stems drawn
  and aligned (equal boxes, equal peaks windows, start where placed); zoom and scroll windows equal
  for both stems; missing, damaged (size) and rebuild-needed placeholders with labels, group warning,
  healthy sibling intact and no further request for the bad source; folded overview warning; Play
  disabled with message, Space does nothing, mute/removal re-enable; export refused by the engine for
  a damaged stem; same-size corruption refused by the engine on Play; healthy playback; 17 clips
  never exceed 4 requests in flight; an obsolete request is cancelled and its (rewritten, full-height)
  answer never drawn; an answer for a closed project never shows in the next one.
- Waveform data versus audio: a stem with only its peaks removed shows "Rebuild needed", keeps Play
  enabled and plays; an original with only its peaks removed plays after the engine's one-sample
  answer; an original whose decoded media is removed disables Play with the engine's text and
  muting its track restores it. Unit tests cover the classification and an aborted running request
  freeing its queue place.
- Mutation checks (also: treating a stem's rebuild state as blocking, and ignoring the engine's
  answer for an original, each fail their tests): removing the `enabled` guard, the abort/key protection and the Play guard each
  make the matching test fail. The closed-project test pins the outcome only (the page always passes
  through the start screen, so the component unmounts).

Nothing here changes the v0.2.0 musical accuracy thresholds, the support for the development PC, or
the 2027-01-31 v1.0.0 target.
