# S4k: group-linked editing (as built)

Baseline: `72c92e3`. Engine (manifest format 5, ADR-0023) and UI. No dependency or model change.

Engine
- `Clip.link_id` (optional). Set only when one placement request places two or more sources.
  Format 1-4 projects load unchanged with no links; nothing is linked by the upgrade. A manifest is
  rewritten as format 5 only on the next edit, and the previous file stays as `project.json.bak`.
- `move`, `trim`, `reset-trim` and the new `split` apply to every member of a link in one
  `ProjectService.edit` (same sample delta, same range, same cut), or to none; a refusal leaves the
  manifest byte-identical. `linked: false` edits one clip and keeps the link (a nudge). `delete`
  removes one clip unless `linked=true`. `unlink` and `POST /api/project/links` (clips on different
  tracks covering the same range) remove and create links.
- Split: left halves keep their ids and link, right halves share a new link.

UI
- A second toolbar under the edit bar: "Move clip to playhead", "Split at playhead", the link state
  of the selected clip, "Edit linked clips together" (on by default), "Unlink", and "Link with N
  aligned clips". Trim and reset use the same switch.

Tests
- `engine/tests/test_linked_editing.py` (18): linked move, trim, split, delete, unlink, relink,
  refusals with byte-identical manifests, 3 seeded random edit sequences after which the stems
  still sum to the parent within 1e-6, format 4 opened read-only-unchanged then upgraded with a
  format-4 `.bak`, a format-4 reader refusing format 5, a malformed link refused (recovery from
  `.bak` is announced), API routes, save/reopen and backup/restore keeping links.
- UI: `tests/unit/links.spec.ts` (3), `tests/e2e/separation-links.spec.ts` (4).
- Mutation check: ignoring links fails 12 engine tests.

Limits
- Clips cannot be dragged in the timeline (they never could); moving is "Move clip to playhead".
  Click picks a clip and sets the playhead; arrow keys then move the playhead.
- A nudged member (offset) makes a linked trim fail when the range is not inside every member; the
  message names the clip.
- Only test-double stems exist, so the sum check is against the mid/side double.
