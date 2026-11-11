# S4h: stem management (as built, awaiting review)

Baseline: `4c0ced9`. UI only: no engine, manifest, dependency or model change.

- `separation/StemManagement.tsx` replaces the plain stem list in the separation panel.
- Remove is enabled from the engine's `removable` flag. When a stem is in use the button is disabled
  and the row says what uses it (clips, samples, derived stems, analysis corrections), from the
  engine's `usage`. If the listing is stale and the engine refuses (409), its message is shown as an
  alert and nothing changes. Removal edits the manifest only; the UI deletes no file and says so.
- "Verify stem files" calls the stems listing with `verify=true`, shows the engine's integrity result
  (all match, or the number damaged or missing) and displays the verified listing until a newer one
  replaces it.
- Tests: e2e `separation-stems.spec.ts` (4: success, in-use disabled with usage text, 409 refusal via
  a labelled listing rewrite, verify), ×3 repeat.

Limits: verification re-hashes in the engine on the request thread (no progress); there is no undo
for Remove besides re-running the separation; only test-double stems exist to exercise it.
