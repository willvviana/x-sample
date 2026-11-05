# S3: separation API, integration plan (for review; nothing implemented)

Status: **implemented, awaiting review** (ADR-0021). Builds on S2 (commit 2919e2e, ADR-0020). The
owner approved: test doubles hidden outside a development switch; stems are not separated again yet;
purpose chosen per request (`local_edit`, `publishing`), publishing refused without verified rights.

## 1. Scope

Project routes (not `POST /api/jobs`; `separate_audio` stays `public=False`) that let the UI start a
separation, follow it, list stems with their rights state, and remove unused stems. No UI code
(S4), no real model (S6), no publishing gate (S7).

## 2. Routes (all token-protected, loopback, Host/Origin validated like the others)

| Route | Purpose |
|---|---|
| `GET /api/separation/models` | Registered models: id, stems, sample rate, whether it is a test double, `clearance` per purpose and the blockers in words. Test doubles are listed only when `allow_test_double` is enabled in settings. |
| `POST /api/project/sources/{id}/separate` | Body `{model_id, purpose, overlap?}` (`extra="forbid"`). Checks: project open, source exists with media, source is not itself a stem (limit from S2), rate matches the model, the model permits the purpose (`Rights`), disk space (`disk.require_free`) and the VRAM/RAM budget. Returns `202 {job_id, run_id}`. A repeat of an identical request while one runs returns the running job. |
| `GET /api/project/sources/{id}/stems` | Stems derived from a source: id, stem name, model id/version, backend, status (`ok / missing / damaged / needs_rebuild`), size, `clearance`, `publishable` (from `blockers_for_derived`) and the blocker text. |
| `DELETE /api/project/stems/{id}` | `ProjectService.remove_stem`. Returns `409` with the referencing clip/sample/correction/child when refused. Files stay (see §5). |
| Job status | Existing job routes; the result adds `promotion` (`added / existing / repaired / adopted / discarded`) once `_on_job_finished` has run. |

## 3. Behaviour to fix before exposing it

- **Promotion outcome is currently only logged.** Keep the report on the finished job (in-memory
  record, not the manifest) so the UI can show "added 4 stems" or "discarded: project closed".
- **Clearance in every response** comes from the stored license snapshot, never recomputed from
  a model that may be gone. Test-double stems always report `publishable: false`.
- **Cancel** during separation removes only that run's staging folder (already true).
- **Concurrency:** one separation per project at a time; a second request returns the first job
  or `409`. The GPU rule (one GPU job) is already in `JobManager`.
- **Errors** are specific and carry no paths outside the project: unknown model, rights refuse the
  purpose, no disk space, source is a stem, rate mismatch, project closed.

## 4. Tests

- Security: every new route rejects missing/wrong token, foreign Host/Origin and preflight.
- Validation: unknown fields, bad ids, source that is a stem, purpose refused by rights, disabled test double.
- End to end with the real worker on the test double: submit, progress, promoted stems listed, rights fields correct, cancel mid-run leaves the project unchanged.
- Remove: refused while referenced (409 body), allowed when unused, manifest otherwise identical.
- Closed/switched project during a job: nothing written, status says discarded.
- Schema: `npm run gen:api` equivalent (via `python -m xsample.cli export-openapi`) is byte-identical to `ui/src/api/schema.d.ts`; `npm run check` passes.
- Full gate on the staged tree, as for S2.

## 5. Future work: garbage collection of unreferenced stems (not in S3)

Stem files and peaks outlive removed sources (ADR-0020 note 9). A later milestone adds a
user-confirmed cleanup: list candidates with sizes, refuse anything referenced by the manifest,
a backup or a running promotion, never follow links, delete nothing automatically, and log what it did.
S3 deliberately exposes **no** delete-files route.

## 6. Decisions for the owner

1. Settings flag name and default for listing test doubles (suggest: off outside tests/dev).
2. Whether stems may be separated again (stem as input) now or in a later milestone (suggest: later).
3. Whether `purpose` is chosen per request or fixed to `local_edit` until S7 (suggest: per request, refused when rights do not allow it).

## 7. Implementation notes (differences from this plan)

- A dedicated `GET /api/separation/jobs/{id}` returns the safe job view (the plan reused only the generic job route). The generic `/api/jobs` routes also return the sanitized view for separations.
- The view has a single `phase` (`processing`, `failed`, `cancelled`, `promotion_pending`, `promoted`, `discarded`, `promotion_failed`); `complete` is false while promotion is pending.
- A job id is only served while its own project, or no project, is open (ownership).
- Test separators are enabled by `EngineSettings.enable_test_separators` (hidden CLI flag `--enable-test-separators`), not by a general test-tasks flag.
- `publishing` is also refused in `registry.open`, so the worker enforces it when the API is bypassed.
- Not implemented, as planned: stems as separation input, file garbage collection, any UI.
