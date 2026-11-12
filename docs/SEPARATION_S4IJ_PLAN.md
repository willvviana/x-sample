# S4i and S4j: export check, export clipping warning, preview limit (as built)

Baseline: the S4k commit. Engine route and UI. No manifest, dependency or model change.

S4i, export check
- `GET /api/project/export-verdict?kind=selection|sample&sample_id=&start=&end=` (read-only).
  It lists the sources an export would contain, following the mix rules: muted tracks, tracks
  excluded by a solo, tracks at zero gain and clips outside the range are left out. For each stem
  it gives the model, `test_double`, the license clearance and the blockers stored with the stem.
- `local.allowed` is always true: local export is never restricted. `publishing.blocked` is true
  when any contained stem has a model-license blocker, with the reasons.
- `blocked: false` is not a clearance. The answer carries a note that rights to imported or
  recorded audio are not checked, and the page words it "no model-license blocker found".
- UI: the two lines appear under the edit bar for the current selection and next to each sample.
- Export clipping: the export record now stores `peak` and `clipped_samples` (in the free-form
  `processing.output`, so no manifest change). The Exports list shows a warning on a file that
  clipped; for float files it says the values are kept but players will clip.

S4j, preview limit
- A preview is at most 120 s (engine `preview_max_seconds`). When more was asked for, the page
  says which window plays ("playing 0.00 s to 120.00 s of 123.00 s"). Without a selection the
  playhead moves to the window end when it finishes, so Play continues; with a selection the note
  says to select a shorter range. Export is not limited.

Tests
- `engine/tests/test_export_verdict.py` (5): originals, test-double stems, mute/solo/zero gain,
  ranges, samples, read-only (manifest bytes and revision unchanged), input validation, auth,
  local export succeeding with a test-double stem and recording its level.
- UI: `tests/unit/export.spec.ts` (3), `tests/e2e/separation-export.spec.ts` (4).

Limits
- No real model exists, so a cleared stem appears only in unit fixtures.
- The UI limit (120 s) is a constant matching the engine default; if the engine is configured
  lower, its refusal message is shown instead of the note.
- Older export records have no level data and show no warning.
