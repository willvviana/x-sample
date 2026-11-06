# S4c: collapsible stem groups on the timeline (as built, awaiting review)

Baseline: `e51cd08` (S4b). Status: **implemented in the working tree, not committed**. S4c puts the
stems of a separation run on the timeline with one atomic request and shows them as one collapsible
group. UI work only: no engine, manifest, model, dependency or Windows change. `schema.d.ts` is
untouched.

The honesty rule of `docs/SEPARATION_S4_PLAN.md` section 3 holds: the only separator is a test
double (`center`, `sides`). Group labels are `<source> · <model id>`; instrument words are never
produced by the UI, and groups of test doubles carry a "test double" badge.

## Approved decisions (as built)

1. **Group identity is derived, nothing is stored.** A group is one *run* of one parent source:
   `parent_source_id` plus the run identity `model_id | model_version | model_identity |
   segment_samples | overlap` (`groups.ts: runIdentity`). The engine's `provenance_key` cannot be used:
   it is per stem (it includes the stem name), found out by the first end-to-end run. The same model
   and settings on the same audio give the same stems, hence the same group; another model or other
   settings is another group, so runs never merge. A track belongs to a group only if all its clips
   are stems of that one run; a track mixing runs, or stems with ordinary audio, stays an ordinary
   track. Labels of two runs of the same model on one parent are numbered `(2)`.
2. **Placement position:** the playhead by default (rounded to a whole sample), or an explicit
   "start of the project (sample 0)".
3. **Collapse state** is a browser preference per project (`localStorage`, key
   `xsample.stemgroups.v1.<project id>`), never in the manifest; unavailable or damaged storage means
   expanded. Folding is not an edit (revision unchanged).
4. **Collapsed header:** group label, "N stems", badges, and a compact overview strip with one small
   waveform per stem (same peaks route and cache as lanes).
5. **The original is not placed automatically.** "Also add the original recording" is an unticked
   option with a note that levels add up and can be louder or clip. It is disabled with an
   explanation when the original already has a clip (the normal case: import places it).

## Run identity: what the persisted data allows

The manifest stores no run-level id for stems. The engine's `run_id` exists only in the job and the
history record of `add_separated_sources`. It could not name a group anyway: a stem's source id is
`src_` + the first 12 hex of its per-stem `provenance_key`, a hash of (stem, parent PCM, model id,
version, identity, segment, overlap), so the same model and settings on the same audio produce the
same stems again and they are not added a second time. Two "runs" with equal settings are therefore
the same stems, and two with different model or settings differ in `derived`. The group identity
(`parent_source_id` + `runIdentity`) is thus exact for what is stored, survives save, close, reopen
and a copy of the project folder (it reads only `derived` fields in the manifest), and needs no
manifest change. Limit: a stem set that was only partly added (some stems removed) still forms one
group with the stems that remain.

## Behavior

- Panel section "Add stems to the timeline" (`StemPlacement.tsx`) per run of the selected source:
  "Add N stems" (only stems with no clip yet, so nothing is placed twice), "All on the timeline"
  when complete. One request per click (a ref guard plus a disabled button), through the existing
  `POST /api/project/placements` (same `at`, `source_in = 0`, full length). Before asking, it re-reads
  the stems and the project and refuses, adding nothing, if a stem is gone, no longer belongs to the
  source, or already has a clip. An answer for another project is ignored.
- Timeline (`Timeline.tsx`): group tracks are gathered at the position of the group's first track
  under a header with a disclosure button (`aria-expanded`, Space/Enter do not reach the timeline's
  play shortcut). Lanes keep every existing operation per clip; the UI does not link edits of the
  group (that is S4k). Collapsing changes presentation only: clips, playback and render are the same.
- Licensing is shown from the engine's data: "test double", "local use only" (reasons in the title).

## Tests

- Unit `tests/unit/groups.spec.ts` (identity and runs, lane order, run listing, placement sample,
  licence note, collapse storage including damaged/throwing storage).
- End to end `tests/e2e/separation-groups.spec.ts` (isolated engine): playhead placement
  (request `at` equals the displayed playhead, all clips equal `timeline_start`, `source_in = 0`,
  `duration = frames`), sample 0, original option both ways, labels and badges, double click gives
  one request, fold leaves manifest and rendered mix byte-identical and Play works, fold persistence
  per project (same group id in a second project does not inherit it), two runs never merge, vanished
  stem refusal with a stale view, answer after close, editing one stem leaves its sibling, keyboard
  and widths 1920/1366/1024/800/390 without overflow or covered controls; an older stem-list read
  that arrives after a newer one, and one for a closed project arriving in the next, are ignored
  (both fail when their guard in `useProjectStems` is removed); removing the last clip of a stem hides
  the group but keeps the stem and its files; placement copies no media (file listings equal), and a
  request with an unknown, deleted or foreign-project stem is refused whole; export bytes and mix are
  equal before and after folding; the header says edits are per stem. The stem read keeps the previous
  answer of the same project while a newer read is in flight (no blinking badges) and applies an answer
  only if its project is still open and no newer revision was applied.

## Corrections and limits found while building

- **S4b claim corrected:** `docs/SEPARATION_S4B_PLAN.md` and the S4b report said the panel is keyed by
  project id; the S4b commit's `Workspace.tsx` did not have `key={project.id}` (a failed edit that was
  not verified). The project-keyed remount was introduced in S4c, and a correction note is added to
  the S4b document in this commit; history is not rewritten. The engine refuses to open a project while another is open, so the UI
  always passes through the start screen and the panel unmounts anyway; the key and the `same()`
  guards in `StemPlacement` are defence in depth, and no test can discriminate them (mutation checks
  confirmed: removing them changes no outcome).
- Groups are derived, so removing a stem's last clip changes the display.
- The unplaced-stem logic counts any clip of the stem, not only on a given position.
- Only test doubles exist, so nothing here has run on a real model.
- Narrow screens keep the DOM-before-visual order noted in S4b.

Nothing here changes the v0.2.0 musical accuracy thresholds, the support for the development PC, or
the 2027-01-31 v1.0.0 target.
