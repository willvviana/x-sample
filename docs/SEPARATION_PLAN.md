# Source separation: integration plan and licensing decision matrix

Status: **proposed, not approved, not committed.** Builds on the weight-free foundation
(`engine/src/xsample/separation/`, commit 84b4441). Evidence for every license statement is in
`SEPARATION_LICENSES.md`; objective-test criteria are in `SEPARATION_SPIKE.md` §4.
Everything below runs on synthetic audio and the `test-mid-side` test double until a model is
approved. No weights, dependencies or Windows features are needed for milestones S1-S5.

## 1. Milestones

Each milestone is a separate commit with its own approval, and the gate (`xsample gate run`,
full `run-smoke-tests.ps1 -Full`) must pass first.

| # | Milestone | Content | Needs approval for |
|---|---|---|---|
| S1 | Job and worker | `separate_audio` kind in `jobs/kinds.py` (`public=False`, `extra="forbid"` params: source id, model id, purpose, stems, segment and overlap), VRAM/RAM estimates from the model's declared info, worker task in `workers/tasks.py` that opens the model through `SeparatorRegistry.open(model, purpose)`, streams via `separate_stream`, reports progress, checks `ctx.cancelled()` between segments | nothing external |
| S2 | Stem storage and provenance | Stems written as new immutable linked sources (never touching the original; ADR-0006/0009), integer-sample positions, applied in `EngineState._on_job_finished` through `ProjectService.edit`; manifest records `StemProvenance` (model id and identity, weights hash, params, input media hash, cache key, license evidence and purpose); sidecar cache keyed like analysis results; manifest schema version bump with migration | ADR for the manifest change |
| S3 | API (implemented, awaiting review, ADR-0021) | Project routes only (not `POST /api/jobs`): start, status, list stems, delete stems; responses expose the clearance state; `npm run gen:api` | nothing external |
| S4 | Editor | Multitrack timeline shows stems as tracks grouped under the source, mute/solo, a visible license badge (local-only / research / publishing-blocked), export of stems; the UI holds no audio logic | nothing external |
| S5 | Objective tests and resource limits | Harness from `SEPARATION_SPIKE.md` §4 on synthetic mixtures with known stems; flat-memory, cancel latency, crash and timeout, 10-minute chunked runs on CPU | nothing external |
| S6 | Real adapter | `runtime/adapters.py` ONNX session for the approved model; `separation.PINNED` size and SHA-256 trust root; CPU first, DirectML only after a strict profiled run and CPU parity (same rule as Beat This!) | **model choice, download, torch export venv** |
| S7 | Publishing gate | Export and publishing refuse any stem whose provenance has unresolved or restricted rights | legal decision |

## 2. Design points

- **Model adapter and resources.** A model declares `SeparatorInfo` (stems, sample rate,
  segment, overlap, RAM and VRAM estimate, license evidence). The job estimate comes from that,
  so budgets (6.5 GiB VRAM, 4 GiB RAM per worker, one GPU job at a time) are enforced by the
  existing manager. The API process never imports onnxruntime.
- **CPU fallback and DirectML.** CPU is the reference and always available. DirectML is
  reported only after a strict run of the first segment and a parity check against CPU; if it
  fails or is slow (recurrent layers were about 200x slower for CREMA), the job runs on CPU and
  the result says why. Segment size is chosen from measured per-segment timings.
- **Cancellation, errors, progress.** Progress per segment; `Cancelled` between segments with
  partial output discarded; a model returning the wrong shape, NaN or a bad re-sum fails the
  job with a specific error (already tested on the test double); worker crash, timeout and
  memory limit follow the existing manager behavior.
- **Replaceability.** Editor, worker, API and manifest see only stem names, provenance and
  clearance, never a model type. Changing the model changes the cache key and provenance, not
  the schema.
- **Privacy.** Audio never leaves the machine; no automatic downloads; models are installed
  only from verified local files.

## 3. Test plan (synthetic first)

| Area | Test | Criterion |
|---|---|---|
| Correctness of streaming | overlap-add equals whole-signal processing | max error at float32 noise (done) |
| Re-sum | sum of stems vs input | ceiling -20 dB proposed (pre-registered) |
| Quality | synthetic mixtures with known stems, own NumPy SDR | reported separately, not comparable to museval |
| Memory | 10 s vs 240 s vs 10 min | growth at most 10 percent |
| Cancel | cooperative and forced | within one segment, no partial stems stored |
| Failures | crash, timeout, memory limit, bad model output | job fails with a stated reason, project unchanged |
| Backend parity | CPU vs DirectML (only with a real model) | SNR at least 40 dB, placement verified by profile |
| Project | stems survive save, reload, restore; originals byte-identical | manifest round trip |

## 4. Licensing decision matrix

"Confirmed" means a primary source states it. Nothing here is legal advice.

| Option | Code | Weights | Training data | Outputs | Commercial publishing today |
|---|---|---|---|---|---|
| HTDemucs (and ft, 6s) | MIT (confirmed) | not stated; maintainer says unclear, 6s likely non-commercial | MUSDB18-HQ plus extra data, partly research-only | not addressed | **No evidence.** Local use only after an owner waiver |
| Open-Unmix `umxhq` | MIT (confirmed) | MIT on Zenodo (confirmed as stated) | MUSDB18-HQ, academic use only | not addressed | **Unresolved:** weights say MIT, training data say academic |
| Open-Unmix `umxl` | MIT | CC BY-NC-SA 4.0 | extra data | not addressed | **No:** non-commercial |
| Spleeter | MIT | model terms not found in the README | undisclosed | not addressed | **No evidence** |
| MDX23C, RoFormer, UVR, karaoke checkpoints | varies | none stated | undisclosed | not addressed | **No evidence** |
| SAM Audio | custom | gated custom license, text not read | not seen | not seen | **Unknown until the text is read** |
| Own model trained on licensable data | ours | ours | we control | ours | **Possible**, slowest; needs datasets with commercial licenses and compute |

Evidence still needed before any model is used for commercial publishing:
1. A written weights license that permits commercial use and redistribution (or a written grant from the rights holders).
2. A training-data statement showing the data permit commercial model training and output use, or a rights-holder or counsel opinion that the weights are unaffected.
3. A statement that outputs (stems) carry no restriction from the weights license.
4. Redistribution terms if the model ships with the app or a backup.
5. The pinned file's SHA-256 and the license text archived next to it.

## 5. Proposed next milestone

**S1 + S2 on the test double** as one reviewable change (or S1 alone first), since they need no
approval from outside the repository. Draft rights-holder questions (HTDemucs weights,
Open-Unmix training data, SAM Audio terms) are a separate, unsent document.

## 6. S2: persistent stems (implemented, awaiting review; decisions below were approved)

Decision record: ADR-0020 in `DECISIONS.md`. Work, in order:

| Step | Content | Tests |
|---|---|---|
| S2a | `Source.derived`, `origin="separation"`, `FORMAT_VERSION = 4`, integrity rules, derived-aware validators | format 1, 2 and 3 fixtures load unchanged and are written as 4; a format-4 manifest is refused by a format-3 reader (simulated); round trip; invalid parent; media/stored mismatch; ancestor cycle |
| S2b | The worker also writes peaks for each staged stem, so the API process does no audio work | peaks match a direct computation; cancel removes them |
| S2c | `separation/promote.py`: verify, rename into `sources/` and `analysis/peaks/`, then one `ProjectService.edit` | success; idempotent repeat; any bad stem promotes nothing; crash between rename and edit (injected) leaves only unreferenced files and a repeat adopts them; staged hash mismatch; two promotions racing on one project; project closed or changed before the job ends |
| S2d | `EngineState._on_job_finished` calls promotion for `separate_audio`; staging removed after success | engine integration with a real worker: staged folder gone, sources exist |
| S2e | Source status (`ok / missing / damaged`) in the view; `verify_project` covers stems; `mix_plan` and export refuse damaged stems with a named message | delete a stem file; flip a byte; read-only attribute; repair by re-running (same PCM hash) |
| S2f | `remove_separated_stem` edit (refused while referenced) with a history entry shaped for a future inverse | add then remove restores the manifest exactly; refusal when a clip uses it |
| S2g | Backup and restore of a project with stems | `.xsbackup` create, tamper, restore |

Approved decisions: (1) float32 WAV, compressed archival storage is a later optimization; (2) a project closed before the job ends gets the staged stems discarded and is never modified; (3) disk space is checked before separation and before promotion; (4) a stem referenced by a clip, sample, correction or another stem cannot be removed. Differences found while implementing are listed in ADR-0020 (implementation notes).
