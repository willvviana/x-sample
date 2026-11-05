# v0.3.0 source separation: architecture and HTDemucs feasibility spike

Status: **2026-11-05. Nothing downloaded or installed.** The model-agnostic core
(`engine/src/xsample/separation/`: stems, license evidence and policy, streaming engine,
provenance, registry, a weight-free test separator) is implemented with tests; no real model is
wired in. The full license evidence is in `docs/SEPARATION_LICENSES.md`. This document is a
proposal for owner review. It does not change `docs/ROADMAP.md` v0.3.0 acceptance criteria. The
spike's sections 5 to 7 list what needs approval before anything is fetched.

## 1. Goal and scope

Requirement [3] (separate vocals and instruments) and everything that depends on it:
instrument removal and replacement [5], per-stem analysis [2], transcription [T], and the
vocal path [W]. The v0.3.0 acceptance criteria are unchanged:
- A 10-minute track is separated on the RX 5700 XT within the 6.5 GiB VRAM / 4 GiB RAM budgets.
- Memory stays flat with duration.
- SDR is measured on a licensed reference set.
- Stems re-sum to the mix within a documented error.
- Cancel and crash tests pass.

## 2. License verification (2026-11-05): blocking finding

The earlier plan said HTDemucs was "MIT (code and weights)". **That was wrong.** I read the
primary sources:

| Item | What the source says | Source |
|---|---|---|
| `demucs` code | MIT ("Demucs is released under the MIT license as found in the LICENSE file") | [facebookresearch/demucs](https://github.com/facebookresearch/demucs) |
| Repository status | Archived by the owner on 2025-01-01, "no longer working at Meta, … not maintained anymore". Bug fixes only in the fork | same |
| Fork | `adefossez/demucs`, v4.1.0 (dated 11/07/2026 on the page): "I'm not actively working on Demucs anymore, so expect slow replies and no new feature for now." Pretrained models are now hosted on Hugging Face | [adefossez/demucs](https://github.com/adefossez/demucs) |
| **Weights** | "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose." The 6-source variant "was trained only on Meta internal dataset, which likely means CC-NC-BY". "I sadly cannot help granting a license." | adefossez/demucs README |
| Weights, community | Several Hugging Face threads ask for commercial clarification and get no maintainer reply. An older maintainer position (issues #267, #327, #508) was that the weights are for scientific purposes. Some model cards carried `license: mit` and later removed it | [HTDemucs-ft discussion #2](https://huggingface.co/adefossez/HTDemucs-ft/discussions/2), [HTDemucs discussion #1](https://huggingface.co/adefossez/HTDemucs/discussions/1) |
| Training data | `htdemucs` / `htdemucs_ft`: MUSDB18-HQ plus 800 extra songs (not described) | facebookresearch/demucs README |

Alternatives checked, same question:

| Model | Code | Weights | Quality (published) |
|---|---|---|---|
| Open-Unmix `umxhq` | MIT | **MIT, stated on the Zenodo record** ([3370489](https://zenodo.org/records/3370489)); trained on MUSDB18-HQ, whose tracks "can only be used for academic purposes", so training-data rights are unresolved | SDR vocals 6.25, drums 6.04, bass 5.07, other 4.28 (median, MUSDB18) |
| Open-Unmix `umxl` | MIT | "only licensed for non-commercial use (CC BY-NC-SA 4.0)" | vocals 7.21 |
| Spleeter | MIT | Not stated in the README (a JOSS paper says the models are MIT); training data not stated | no SDR table in the README |
| BS/Mel-Band RoFormer, UVR/MDX checkpoints | varies | usually unstated | not assessed |

([Open-Unmix](https://github.com/sigsep/open-unmix-pytorch), [Spleeter](https://github.com/deezer/spleeter).)

**Conclusion.** No separation model I found has a complete, confirmed chain (weights license,
commercial use and training-data rights). The closest is Open-Unmix `umxhq`, whose weights carry
an explicit MIT grant but were trained on research-only data. Everything else rests on MUSDB
(research use) or undisclosed data, with no weights license stated. HTDemucs is still the
best technical fit (about 9.0 dB SDR on MUSDB18-HQ, versus 4 to 7 dB for the alternatives).

What follows from that, and what is **your decision**:
- **Local, personal use** is the project's default, and the weights can run on this machine.
  Project rule: "record restrictions in the registry and show them to the user." The manifest
  entry would carry `license_status: unclear`, and the UI would show it.
- **Publishing output** (requirement 14, 10 videos and 10 Shorts a week) is the exposure. Stems
  and mixes derived from separated audio are the user's own sample material, but a model whose
  weights may be research-only could constrain commercial use. I cannot resolve this. Written
  clarification from the maintainers or Meta is not available ("I sadly cannot help").
- **Options:**
  1. Proceed with HTDemucs for local development, record the status, and show it in the UI
     and in export metadata. Revisit before release.
  2. Use a model with a clearer license, accepting lower quality, and re-measure.
  3. Seek a legal opinion or Meta's written position before building on it.
- **Not an option:** quietly assuming MIT.

The policy is already enforced in code: an uncleared model needs a recorded owner decision even
for local use, and content derived from it can never be published. Until you decide and approve
downloads, no real model is wired in.

## 3. Architecture (v0.3.0)

Follows the existing patterns (ADR-0005, ADR-0007, ADR-0012, ADR-0013). **Implemented and tested
(no weights):** stem vocabulary, license evidence and publishing policy, the streaming
overlap-add engine (memory is O(segment); output is identical to whole-signal processing for a
linear model), cancellation and progress, provenance with cache keys and the publishing gate, the
registry, and a synthetic mid/side test separator. **Not yet built:** the `separate_audio` job and
worker task, the ONNX adapter, project integration, API routes and UI. A model is only a
`Separator`, so replacing HTDemucs with another model changes none of the rest.

**Job.**
- A new `separate_audio` kind in `jobs/kinds.py`: `public=False` (project routes only), strict
  `extra="forbid"` params.
- Params: source id, model id, stems (all or a subset), segment seconds, overlap, backend
  preference.
- Declared VRAM and RAM estimates, taken from measurements.
- Progress after every chunk; `ctx.cancelled()` checked between chunks.

**Worker.**
- A new task in `workers/tasks.py` calls `runtime/adapters.py`. The API process never loads ONNX
  Runtime or touches the GPU.
- The worker hashes the model bytes it loads against a new `separation.PINNED` (the trust
  root, as for `beat_model.PINNED`). The manifest in `runtime/model_manifest.json` gets a
  matching entry and a test keeps the two equal.
- Same strict DirectML rules as the beat model: a profiled first chunk and a CPU parity
  check. Otherwise the job runs on CPU and the result says why.

**Signal path.**
- Decode with ffmpeg, resample to 44.1 kHz stereo (the model's rate), and process in segments
  with overlap.
- HTDemucs takes at most 7.8 s segments (343,980 samples at 44.1 kHz). A 10-minute track is
  about 103 segments at 25% overlap.
- The STFT/iSTFT runs in NumPy **outside** the graph, as in ADR-0012. The model graph is the
  real-valued transformer and convolution core. Reasons: ONNX's `STFT` cannot return the complex
  outputs the model uses, and an in-graph inverse STFT has been reported to unroll into about
  24,700 `ScatterND` operations that exhaust DirectML memory
  ([ferrite-stems](https://huggingface.co/ferrite-stems/htdemucs-onnx-dml),
  [DEV article](https://dev.to/stevecase430/i-exported-ht-demucs-ft-to-onnx-in-2026-4-blockers-everyone-else-gave-up-on-4f8k)).
  Those are third-party reports, not measurements of ours.
- Overlap-add with a triangular weight. Peak memory is one segment plus accumulators, which
  keeps it flat with duration.

**Results (non-destructive, ADR-0006).**
- Stems are written as new immutable sources with provenance: parent source id, model id and
  hash, parameters, backend and timings. Positions are integer samples.
- A sidecar caches the result under a key of PCM hash, model identity, parameters and schema
  version. A different model gives a different key.
- Stems enter the manifest only through `ProjectService.edit`, with undo.
- A track is not replaced: the original stays, and stems are linked tracks (mute or keep).

**Manifest and restore.** Add the model to `model_manifest.json` (source, recipe, pins) and to
the backup categories, so the migration tooling covers it. The export recipe belongs in an
isolated temporary venv, as for Beat This!.

**UI.** The engine stays the source of truth. The UI offers "separate", shows progress and the
license status, and lists the stems. It holds no audio logic.

## 4. Expectations (estimates to be measured, not results)

| Item | Expectation | Basis |
|---|---|---|
| CPU speed, `htdemucs` | about 1.5× the track duration (upstream: "processing time should be roughly equal to 1.5 times the duration of the track"; the CPU is not stated). A 10-minute track would take about 15 minutes | upstream README, unverified on the 3700X |
| `htdemucs_ft` | about 4× that: about 60 minutes for 10 minutes. Probably not viable on CPU | upstream README |
| GPU memory | upstream: at least 3 GB, about 7 GB with defaults. Our budget is 6.5 GiB, so the segment length must be chosen from measurement | upstream README |
| DirectML | Unknown. Risks: attention and `Gemm` placement, any op that falls back to CPU, memory growth, driver timeouts on RDNA1 | DirectML gaps found so far: `Det`, `Unique` |
| Quality | up to about 9.0 dB SDR (MUSDB18-HQ, upstream). Not comparable to anything we measure on other data | upstream README |

## 5. Objective tests (fixed before the first measurement)

Thresholds below are proposals for you to confirm. Once confirmed they are not changed
to fit results. Results are reported as measured, and a missed threshold is a failure.

**A. Model correctness (no ground-truth stems needed).**

| Test | Pass condition |
|---|---|
| ONNX (CPU, fp32) vs PyTorch reference on the same segments | per-stem SNR ≥ 40 dB |
| DirectML (strict) vs CPU | per-stem SNR ≥ 40 dB; no node outside `DmlExecutionProvider` unless documented |
| Placement | profiler placement recorded for the first segment |
| Re-sum error ‖mix − Σ stems‖/‖mix‖ | measured and documented per file; proposed ceiling −20 dB |
| Seams at segment joins | boundary discontinuity at join points no larger than elsewhere in the same stem |
| Determinism | two runs give identical output on CPU |

**B. Resources.** Mandatory:
- A 10-minute stereo file separates within the 6.5 GiB VRAM / 4 GiB RAM budgets.
- Worker RSS at 10 minutes is at most 10% above RSS at 1 minute.
- Cancel, crash and timeout behave as for the other jobs.
- Report the real-time factor for CPU and DirectML (no threshold: the measurement decides
  whether `htdemucs_ft` is viable).

**C. Separation quality (needs ground-truth stems).**
- Metrics: SDR and SI-SDR per stem, computed with my own NumPy implementation (no new
  dependency). Say so in every table: it is **not** `museval`'s BSS-Eval and not comparable to
  published numbers.
- Real-audio and synthetic results are reported separately, as in `docs/EVALUATION.md`.
- The data problem, stated plainly:
  - The BabySlakh copy we hold is the **16 kHz** release with the audio stems dropped.
    Re-fetching the 883 MB CC BY 4.0 archive (needs approval) gives stems, but at 16 kHz and
    rendered from MIDI. That is a band-limited, synthetic-instrument check, not evidence for
    real recordings.
  - A 44.1 kHz stem set with a clear license is needed. Full Slakh2100 is far too large to
    fetch. MUSDB18 (including the 7-second excerpts) is research-only licensed. I have not yet
    found a small, commercially clear 44.1 kHz stem set; candidates need checking.
  - Synthetic mixtures made from our own generators have exact stems, but they are not
    realistic.
- Pre-registered rule: no tuning of segment length, overlap, post-filtering or thresholds on the
  quality set. Choices are made on a separate development set.
- Reported numbers: median over tracks of per-track median SDR per stem, plus the worst
  track.

## 6. Spike plan and approvals needed

Nothing runs until approved. Order:
1. **Your decision on the weights license** (section 2).
2. Approval to fetch the `htdemucs` checkpoint (about 80 MB) from the current Hugging Face
   location, and to create a temporary export venv with torch CPU and `demucs` (about 1 to 2 GB
   of pip downloads), like the Beat This! and PANNs exports. I will verify the exact URL and
   record the SHA-256 in the manifest before use.
3. Export the transformer core to ONNX with opset 17 and the legacy exporter, STFT/iSTFT outside.
   Check parity (A), then measure CPU and DirectML (B).
4. Quality set (C): approval for the BabySlakh stem re-fetch, and a decision on a 44.1 kHz
   reference set.
5. Write the results into `docs/EVALUATION.md`. Failures are recorded as failures.

**Fallbacks if the spike fails or the license decision goes against HTDemucs:**
- CPU-only HTDemucs, if DirectML parity or memory fails.
- Open-Unmix `umxhq` (lower quality) if the licensing risk is unacceptable, with the quality
  loss documented.
- Per [W] and [3], vocals-only separation could stay on a lighter model.
- In no case is separation relabelled "optional": instrument removal and the vocal path depend
  on it, and `docs/V1_PLAN.md` says so.

## 7. How separation relates to the v0.2.0 accuracy gaps

Honest scope. The remaining v0.2.0 gaps (from `docs/EVALUATION.md`, held-out data):

| Target | Held-out result | Would separation help? |
|---|---|---|
| Tempo Acc2 ≥ 95% | 0.70 pooled | Partly: running the beat model on a drum stem should help on mixes with drums. The held-out sets are mostly solo instruments, so it would not show there |
| Beat F ≥ 0.85 | 0.74 pooled | Same |
| Key ≥ 80% | MusicNet 0.80 (n=7); GuitarSet 0.56, held-out player 0.40 to 0.47 | Only for mixes with drums and vocals; GuitarSet is a solo guitar, so there is little to remove |
| Chord maj/min ≥ 70% | 0.614 (GuitarSet p03), 0.680 (Winterreise) | Same. The limit there is the chord model and the front end, not interference |
| Singing / R&B | no labelled data | A vocal stem would enable vocal analysis, but without labelled sung data nothing can be validated |
| Instrument tagging on multi-instrument mixes | low recall | Per-stem tagging is the plan |

So separation is **not** a fix for the numbers above, and I will not claim it is. What it adds
is a way to test the right hypothesis: whether analysis on stems beats analysis on the mix.

Proposed method, alongside v0.3.0:
1. **Oracle first.** On any set with true stems, run each analyzer on the true stems, then on
   separated stems, then on the mix. The gap between oracle and separated stems is separation
   error. The gap between oracle and mix is the possible gain.
2. **Keep the held-out discipline.** Decoding and key evidence were chosen on development data
   only. Nothing is tuned on GuitarSet player 03 or Winterreise.
3. **Get labelled data that matches the product** (sung, produced music) with commercially
   compatible licenses. This is the real blocker for the key and chord targets and for
   singing/R&B. I have not found one yet; this needs your input (your own approved
   material, with ground-truth annotations you trust).
4. **Keep the v0.2.0 targets and status exactly as they are.** v0.2.0 stays open. No
   requirement is lowered.

## 8. Decisions needed

1. Weights license: option 1, 2 or 3 in section 2.
2. Confirm or amend the section 5 thresholds.
3. Approve the section 6 downloads (checkpoint, export venv), separately for each.
4. Where do 44.1 kHz stems with a clear license come from?
5. Your own labelled sung or produced material for the accuracy gaps.
