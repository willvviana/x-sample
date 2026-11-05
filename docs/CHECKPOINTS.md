# Approved checkpoints

A checkpoint is a commit that has been pushed and that the owner approved as a known-good state
to restore or migrate from. `scripts/verify-environment.ps1` reads the last row and warns
when the checked-out commit is a different one. Add rows only after the owner approves, and
never rewrite old rows. Record gate results as they actually ran: a gate that was not run is
written as "not run".

Gates: `pytest` = engine pytest; `gpu` = `pytest -m gpu` (with the adapter used);
`lint` = ruff + format + mypy; `ui` = `npm run check`; `e2e` = `npm run test:e2e`;
`mig` = `scripts/migration-acceptance.ps1` level (A = same machine, B = Windows Sandbox,
C = new PC).

| Date | Branch | Commit | Gate results | Open issues |
|---|---|---|---|---|
| 2026-10-29 | dev/v0.2.0 | c8e397e | last pushed commit (= origin/dev/v0.2.0); gate results from that session were not recorded here and have not been re-verified; mig not run (the tooling did not exist yet). Pending owner approval as a checkpoint | v0.2.0 real-audio accuracy below targets (`docs/EVALUATION.md`); CREMA, docs and migration work uncommitted |
| 2026-11-05 | dev/v0.2.0 | a58d27d | **Level A passed** (same machine, offline shared caches, fresh clone of origin at this commit, no patch, 0 changed files): `mig` M1-M11 all pass with 0 failed and 0 skipped; `pytest` 351 passed; `gpu` 11 passed (AMD Radeon RX 5700 XT, strict DirectML); `lint` ruff, format and mypy clean; `ui` pass; `e2e` 15 passed. Gate tools ran through `xsample gate run`. **Level B (Windows Sandbox) and Level C (new PC) not run** - this is not a migration-readiness claim. Approved by the owner as the verified Level A checkpoint on 2026-11-05 | Parent 01ea195 failed M9 on a blocked `mypy.exe` launcher and is not a checkpoint; one unexplained run-5 `python -m mypy` error never reproduced; v0.2.0 real-audio accuracy below targets (`docs/EVALUATION.md`) |
