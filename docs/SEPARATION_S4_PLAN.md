# S4: editor integration of separated stems (plan for review)

Status: **foundations implemented and committed (S4-0 chooser race fix, S4-1 placement API); the
interface is not started.** Everything from S4a on is a plan, and group-linked editing (§6) is a
planned feature that is not authorized for implementation yet.
Builds on S3 (ADR-0021). No model, dependency or Windows change is needed. The UI holds no audio or
rights logic; every statement it shows comes from an engine response.

## 1. Approved decisions (2026-11-05)

1. Stems appear as **collapsible track groups under their original source**.
2. The **placement API comes first**, before the stem editor interface.
3. The **export dialog shows publishing eligibility** (provenance, license restrictions, clear
   reasons), but **private/local export is never blocked** by unresolved commercial rights.

## 2. What exists

- A stem is an ordinary `Source`. Tracks already carry `muted`, `solo`, `gain`, and `mix_plan`
  honours them, so mute/solo/gain need no new engine rule.
- Playback is the engine-rendered preview (`GET /project/render`, at most 120 s, 16-bit WAV) decoded
  by Web Audio. Waveforms come from `GET /project/sources/{id}/peaks`.
- S3: model list with license verdicts, start/status with `phase`, stem list (provenance, license,
  integrity, `usage`, `removable`), guarded removal.
- **S4-1 (done): `POST /api/project/placements`.** Body `{at, items:[{source_id, track_id?, name?}]}`,
  1-16 items, every item starts at `at`. One `ProjectService.edit`, all or nothing. Each clip covers the
  source's full length from sample 0 (`source_in = 0`, `duration = media.frames`, unity time map), so
  stems of a run line up to the sample. No audio is copied or processed. Refuses (409) a missing,
  damaged (full SHA-256 for stems, never the memo) or not-yet-rebuilt source, refuses overlaps on an
  explicit track, and refuses a source whose audio or project changed between check and edit. The
  response lists each clip with `stem`, `publishable` and `publishing_blockers`; ordinary audio reports
  `publishable: null`. History records one `source.place` entry. No manifest change: format 4 and
  older projects work as they are.

## 3. Honesty rule (every milestone)

The only separator in this build is a test double: a mid/side split into `center` and `sides`. The UI
never calls its output vocals, drums, bass or instruments, never offers "Separate stems" in a normal
build (the model list is empty unless the engine reports `test_models_enabled`), and always shows the
engine's note and `genuine_separation`. Labels come from the stem names the engine returns.

## 4. Local export versus publishing

- **Local export** (the existing `POST /project/exports`) stays available for any project content,
  including test-double stems and models with unresolved commercial rights. It writes a file on this
  machine; nothing leaves it.
- **Publishing** is a separate, later action (requirements 13/14, S7). Only that action is gated by
  `blockers_for_derived` / `purpose_blockers`.
- The export dialog therefore shows two independent lines: "Save to this computer: allowed" and
  "Publish commercially: allowed / blocked, because...". The second never disables the first.
- Engine support needed (S4i): a read-only `GET /api/project/export-verdict?kind=&sample_id=&start=&end=`
  that reports which sources actually contribute to that export (muted tracks and silent ranges are
  excluded, as in `mix_plan`), for each stem its model, `test_double`, clearance and blockers, and a
  combined `publishing.allowed` with reasons. It never refuses and never changes anything.

## 5. Milestones

| # | Milestone | Content | Tests |
|---|---|---|---|
| S4-0 | Chooser race (done) | `Workspace` shows a loading state until the first `/api/project` answer instead of the chooser; regression test holds that response back and asserts the chooser never appears. Isolated from separation. | e2e regression; previously flaky test repeated 15 times; workspace spec repeated 5 times |
| S4-1 | Placement API (done) | See §2. | 30 engine tests: sync, atomicity, refusals, older formats, concurrency, race with removal, API contract |
| S4a | Client and job progress | Typed client methods for the S3 routes and placement; one hook that starts a separation and polls `/separation/jobs/{id}` until `complete`, driving text from `phase` (processing, promotion pending, promoted, discarded, promotion failed). Cancel uses the generic cancel route. | hook tests with a stub client; e2e with the hidden test-separator switch |
| S4b | Separation panel | Sidebar: pick an original source, a model (empty list shows "No separation model is installed"), a purpose (`local_edit` / `publishing`, with the engine's reasons when refused), start, progress, cancel. Disk, rate and busy errors verbatim. Stems are not offered as input. | e2e: hidden by default, listed with the switch, refusals, cancel |
| S4c | Collapsible stem groups | After promotion offer "Add stems to timeline" (one `POST /project/placements` with all stems, `at = 0`). The timeline groups tracks whose clips come from stems of the same parent under a header named after the parent; collapse state is UI-only. Groups are derived from `source.derived.parent_source_id`; nothing new is stored. | e2e: tracks created together, aligned at sample level, collapse/expand, reload keeps tracks |
| S4d | Multitrack waveforms | Reuse the peaks route per stem with the existing canvas code on the shared time axis and playhead. A damaged or missing stem draws a labelled placeholder and blocks playback with the engine's message. | e2e with a truncated stem; layout at the existing widths |
| S4e | Synchronized playback | Playback stays the engine-rendered mix, so stems cannot drift. Positions stay integer samples; the UI never converts to seconds for edits. | e2e: a rendered preview of the stem group sums to the parent within float tolerance (center + sides) |
| S4f | Mute, solo, gain | Controls call the existing `PATCH /project/tracks/{id}`; the next preview is re-rendered by the engine. Solo-one-stem is solo on one track. A group header shows mixed state. | e2e: mute/solo change the engine-rendered bytes |
| S4g | Provenance and license indicators | Badge per stem track: "Test double, not real separation" whenever `test_double`; otherwise model id/version; clearance (`cleared`, `unresolved`, `restricted`); `publishable` with the blocker text; details drawer with model identity, backend, overlap, parent PCM hash, checksum, integrity. | e2e: text per case; never claims separation for the double |
| S4h | Stem management | Remove enabled from `removable`; a 409 shows what still uses the stem (clips, samples, corrections, derived); "Verify" calls the listing with `verify=true`. No file deletion in the UI. | e2e: refusal and success |
| S4i | Export publishing verdict | Engine route in §4, then the export dialog shows both lines. Local export remains one click for any content. | engine tests (verdict for originals, stems, muted stems, ranges); e2e: dialog text; local export succeeds with a test-double stem |
| S4j | Preview limits | Previews above 120 s are refused by the engine today. The UI shows the limit and plays windows; a longer or streamed preview is out of scope. | e2e: message at the limit |
| S4k | Group-linked editing (planned) | Engine first (format 5 with `Clip.link_id`, linked move/trim/split, unlink; §6), then the UI behavior on the group header. Not started and not authorized. | engine property and atomicity tests; e2e: dragging a stem clip moves the group; split cuts all stems at one sample |

Updated implementation sequence: S4a (client and job progress), S4b (separation panel), S4c (stem
groups and "Add stems to timeline"), S4d (multitrack waveforms), S4e (synchronized playback check),
S4f (mute/solo/gain), S4g (provenance and license indicators), S4h (stem management), S4k engine
(linked editing, before S4i so the editor never ships with desynchronizing edits; the UI toggle
follows S4h), S4i (export verdict, engine then dialog), S4j (preview limits). Each is its own
commit, reviewed before the next.

Commit boundaries so far: S4-0 alone, S4-1 with its tests and schema, then this plan; one commit per
milestone from S4a.

## 6. Synchronization and group-linked editing

All stems of a run share the parent's length. S4-1 places them with the same start and `source_in = 0`.
Today each stem clip is independent: moving, trimming or splitting one leaves the others where they
were, which is correct for a single track but breaks synchronized stems. Planned feature (S4k, not
authorized yet):

- **Link.** Clips placed together by one placement request with two or more items get a shared
  `link_id` (optional field on `Clip`, default none). Older clips and single placements have none.
  This is stored state, so it needs a manifest format step (additive field, format 5, ADR, migration
  from 1-4, and a format-4 reader refusing format 5 like the earlier steps). Groups shown in the UI
  (§5, S4c) stay derived from the parent source; the link is what editing uses.
- **Linked operations.** `move`, `trim` and `slice` on any member of a link apply the same sample
  delta or the same cut to every member in one `ProjectService.edit`, all or nothing:
  - move: every member shifts by the same integer number of samples; refused if any member would
    overlap another clip on its track or start before zero;
  - trim: the same timeline range is kept on every member (members must cover it; otherwise refused
    with the clip named);
  - split (slice at a timeline position): every member is cut at the same sample; the two halves of
    each member share new link ids so the halves stay linked.
  Delete of a member removes only that clip unless the request says `linked: true`.
- **Opt-out.** `unlink` removes `link_id` from the members; editing a member alone is then possible,
  and the UI says so. A request with `linked: false` edits one clip without unlinking (an explicit
  nudge, for example to fix an offset).
- **Invariants and tests.** After any linked operation all members still map the same source range
  to the same timeline range (relative offsets preserved); a failure on any member leaves the
  manifest byte-identical; concurrent linked and single edits never leave a half-applied link;
  sources and files are never touched. Property-style tests move/trim/split random link sets and
  check the sum of stems still equals the parent within float tolerance.
- **UI.** Link state is shown on the group header ("linked"), with a toggle for unlink/relink of
  selected tracks. Dragging a stem clip moves the group by default; a modifier moves one clip only
  (explicit nudge).

## 7. Limits and risks

- No real-time multi-stem playback: the engine renders one mix at a time, so mute/solo needs a
  re-render (a few hundred ms for 120 s).
- Previews are limited to 120 s (`preview_max_seconds`).
- Stems are float32 WAV; peaks are small. The UI keeps no audio buffers beyond the preview.
- Group display depends on clips; a stem track with no clip is not shown under a group.
- Nothing here changes the v0.2.0 musical accuracy thresholds or the 2027-01-31 v1.0.0 target, or the
  support for the current development PC.

## 8. Open questions for the owner

1. Name for stem tracks created by placement: currently "stem (parent)", for example "center (mix)".
   Keep, or use "parent / stem"?
2. Should S4c place stems automatically after a successful separation, or only on the user's click
   (suggested: click)?
3. Should the export verdict also list non-stem sources, for completeness (suggested: no; only
   separated stems carry restrictions today)?
4. For linked editing (§6): is a manifest format 5 acceptable for `Clip.link_id`, or should links be
   derived from placement history instead (suggested: format 5; derived links break after edits)?
