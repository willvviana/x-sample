# Development progress record

Working record for the autonomous stretch toward v1.0.0 (target 2027-01-31). It is not an approved
checkpoint (`docs/CHECKPOINTS.md` rows need the owner). Update it with every milestone commit.

## Current state

- Branch: `dev/v0.2.0`. Last pushed milestone: **S4d** (`541084c`). In progress: **S4e**.
- `main` and tags untouched (only `v0.1.0` exists).

## Milestones

| Milestone | Commit | Summary |
|---|---|---|
| S4a-S4c | e51cd08, fccf582 and earlier | Separation job following, panel, grouped stem tracks, atomic placement |
| S4d | 541084c | Placeholders for unusable stems, bounded waveform loading, playback blocked on unusable audio |
| S4e | pending | Cancellable preview preparation; verification that stem groups play as the engine's sample-exact mix |

## S4e (as built, awaiting commit)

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

## Blockers and decisions needed

- Genuine separation and music generation need model downloads: not done; evaluation proposal pending.
- Unexplained single 5 s import timeout (cold worker start) is documented in `SEPARATION_S4D_PLAN.md`.

## Next action

Finish the S4e gate and commit; then S4f (stem mute/solo/gain controls) per `docs/SEPARATION_S4_PLAN.md`.
