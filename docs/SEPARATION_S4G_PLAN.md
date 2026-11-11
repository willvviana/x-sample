# S4g: provenance and license indicators (as built, awaiting review)

Baseline: `104830b`. UI only: no engine, manifest, dependency or model change.

- `separation/provenance.ts` (pure) turns the engine's stem listing into badges and a details list;
  `separation/StemProvenance.tsx` renders them. Shown in the separation panel's stem list and under
  every stem track in the Tracks panel (the track's stem is found through its clips).
- Badges: origin ("Test double, not real separation" whenever `test_double`, otherwise "Separated by
  <model> <version>"), model license clearance exactly as the engine reports it (cleared, unresolved,
  restricted), and "Can be published" / "Local use only" with the engine's blocker texts.
- Details (a native `<details>`, keyboard operable, closed by default): kind, model, model identity,
  backend, segment, overlap, re-sum error, parent, parent audio hash and file checksum (first 16
  characters; full values stay in the engine), integrity, creation time and the license terms.
- Nothing is inferred: every value is the engine's. The page never says vocals, drums or
  instruments, and a test double never reads as a separation.

Tests: unit `provenance.spec.ts` (3), e2e `separation-provenance.spec.ts` (3; real test-double
data, and two cases where the route rewrites the engine's listing to a cleared model, and to
unresolved and restricted ones, since no real model exists; the rewrite is a labelled fixture).
Mutation check: describing a test double as a model output fails the unit test.

Limits: hashes are shortened (no copy button); "publishable" is the engine's per-stem verdict, the
export-time verdict is S4i; only the mid/side test double exists, so no real model's data has been
displayed outside the fixtures.
