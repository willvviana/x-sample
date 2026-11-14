# HTDemucs research-only evaluation: licenses, assets and protocol (2026-11-13)

Status: **assets A1, A2 and A3 approved by the owner on 2026-11-13; evaluation done the same
day. Results: `docs/EVALUATION.md`, section "HTDemucs research-only evaluation".**

**Owner decision (2026-11-13):** HTDemucs (`htdemucs`, checkpoint `955717e8`) is authorized for
research-only local evaluation (`research_eval`). The decision does not authorize commercial
publishing or distribution of anything derived from its outputs, and it grants no `local_edit`
or `publishing` use. Downloads stay outside Git; no system-wide Python is modified.
Earlier work: `SEPARATION_SPIKE.md` (architecture, thresholds), `SEPARATION_LICENSES.md`
(evidence for all candidates). This file re-verifies the HTDemucs terms on the day and fixes the
BabySlakh protocol before any measurement. Thresholds are not changed after results are seen.

## 1. License findings, re-read 2026-11-13

| Item | Source read | Finding |
|---|---|---|
| Demucs code | `LICENSE` in `facebookresearch/demucs` | MIT, "Copyright (c) Meta Platforms, Inc. and affiliates". The text covers the "Software" and its documentation. It does not mention models, weights or data. |
| `htdemucs` weights | README of `adefossez/demucs` (the maintained fork) | **Unresolved.** "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose." "I sadly cannot help granting a license". The maintainer asks not to be written to about it. |
| `htdemucs` weights | Hugging Face `adefossez/HTDemucs` model card and API metadata | **No license field and no license text.** Not gated. |
| Training data | same README | "MUSDB HQ dataset + an extra training dataset of 800 songs". The 800 songs are not described. |
| MUSDB18 / MUSDB18-HQ | `sigsep.github.io/datasets/musdb.html` | "the tracks can only be used for academic purposes"; 46 tracks are CC BY-NC-SA 4.0, 2 are CC BY-NC-SA 3.0; access is requested and checked manually. HQ is "identical" apart from the encoding. |
| Outputs | all of the above | Not addressed anywhere. |
| BabySlakh | Zenodo record 4603870 | CC BY 4.0 (attribution: Manilow, Wichern, Seetharaman, Le Roux, WASPAA 2019). |
| Export packages | PyPI metadata | torch: as declared in its package metadata (the expression begins "Apache-2.0 AND …"; the full text is recorded at install), demucs: MIT, onnx: Apache-2.0. They are tools, not shipped. |

Conclusions:
- The MIT license of the code grants nothing for the weights or for separated audio. No source
  grants commercial use of the weights, and the training data was research-only or undisclosed.
- Clearance stays **unresolved**. Use is **research evaluation only**: local, behind a recorded
  owner decision, stems and exports marked as research output.
- **Publishing stays blocked in code** for anything derived from these stems
  (`separation/rights.py`, `provenance.blockers_for_derived`, release sheets). No owner decision
  lifts that block. This evaluation does not change it.
- I am not a lawyer; this table is evidence, not a legal opinion.

## 2. Assets needing explicit approval (nothing fetched yet)

Sizes are from the servers' own headers or index metadata on 2026-11-13.

| # | Asset | Exact source | Size | Kept |
|---|---|---|---|---|
| A1 | `htdemucs` checkpoint, original | `https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th` (the name carries the SHA-256 prefix `8726e21a`, checked after download) | 84,141,911 bytes | yes, in the models folder, hash pinned in code |
| A1' | same weights as safetensors (alternative to A1) | `https://huggingface.co/adefossez/HTDemucs/resolve/main/955717e8.safetensors` (LFS SHA-256 `d9fa1413…7576dd`) + `955717e8.json` (12,087 bytes) | 84,025,440 bytes | one of A1 / A1' only |
| A2 | Export environment, temporary venv outside the repo | `torch==2.15.0+cpu` from `https://download.pytorch.org/whl/cpu` (126,627,285 bytes); `demucs==4.1.0`, `onnx==1.23.2`, `onnxscript==0.7.2`, `soundfile==0.14.0` and their dependencies from PyPI: 38 packages resolved for Windows / Python 3.12 | 168.8 MB download; about 0.7 GB installed (estimate) | no, deleted after the export |
| A3 | BabySlakh, complete archive with audio stems | `https://zenodo.org/records/4603870/files/babyslakh_16k.tar.gz`, MD5 `311096dc2bde7d61c97e930edbfc7f78` | 882,818,115 bytes | stems kept in `eval-datasets` (about 0.9 to 1.1 GB unpacked, estimate; replaces the 152 MB copy without stems) |

Disk: peak about 2.9 GB (archive + unpacked + venv + checkpoint + ONNX export of about 0.1 to
0.2 GB), about 1.3 GB kept. Free on C: 606 GB. Nothing goes into Git.

Recommended: A1 (the file `demucs` itself has always loaded; hash in the name), A2, A3.
A1' matters only if the export must use `demucs` 4.1.0's Hugging Face loader; the export script
will load the local file and make no network call (the venv runs offline after installation).

Network note: on 2026-11-13 this machine had IPv6 only. All four hosts above answered over
IPv6. GitHub did not (it has no IPv6), which is unrelated to these assets.

## 3. Protocol

### 3.1 Data and what it can show

- BabySlakh is Track00001 to Track00020 of Slakh2100: **16 kHz, mono, rendered from MIDI**.
  It is a band-limited synthetic-instrument check. It is **not** evidence for real recordings,
  and no number from it is comparable to published MUSDB results.
- **Held-out split, fixed now:** Track00001 to Track00005 are the development set (segment
  length, overlap, anything else that is chosen). Track00006 to Track00020 are the quality set:
  run once with the frozen choices, reported as measured. A failed threshold is a failure.
- HTDemucs was not trained on Slakh as far as its README says, but its 800 extra songs are
  undisclosed, so "unseen by the model" cannot be proven. Said in every table.
- **Stem mapping** (from each track's `metadata.yaml`): drums = stems with `is_drum: true`;
  bass = `inst_class: Bass`; other = every remaining stem. **Slakh has no vocals**, so there is
  no vocal reference: the vocals output is scored only as leakage (its energy relative to the
  mix, in dB; lower is better). Vocal separation quality is not measured by this set.
- Reference stems are the sums of the mapped stem files. The model input is the sum of the
  three references, so the references are exact; the difference between that sum and `mix.wav`
  is reported per track.
- Rate: the input is resampled 16 kHz to 44.1 kHz and duplicated to stereo; estimates are
  averaged to mono and resampled back to 16 kHz for scoring. The resampler's own round-trip
  error on the references is measured and reported as the ceiling.

### 3.2 Quality metrics

- **SDR** = 10·log10(‖s‖² / ‖s − ŝ‖²) and **SI-SDR** (zero-mean, optimal scaling), in NumPy
  (`xsample.separation.metrics`, tested on signals with known answers). Not `museval` BSS-Eval.
- Per stem and track: whole-track value and the median over 1 s windows (windows whose
  reference is silent are skipped and counted).
- Reported: median over tracks and the worst track, per stem, for the quality set; the
  development set separately. Baseline for context: the mix itself as the estimate of each stem.
- No pass threshold on SDR (no comparable reference exists). The result decides nothing about
  licensing; it informs whether the model is worth the license effort.

### 3.3 Timing alignment

- Per stem: the lag that maximises the cross-correlation between estimate and reference within
  ±50 ms, at 44.1 kHz before the downsampling. **Pass: 0 samples on every stem and track.**
- Output length equals input length exactly. Segment joins: the discontinuity at join points is
  no larger than the 99th percentile elsewhere in the same stem.
- Metrics are computed without lag compensation. If a lag is found it is a defect to fix, not
  to compensate.

### 3.4 Correctness, CPU and DirectML

As `SEPARATION_SPIKE.md` §5, unchanged:
- ONNX on CPU against the PyTorch reference: SNR ≥ 40 dB per stem. Deterministic on CPU.
- **CPU performance** (Ryzen 7 3700X): real-time factor = wall time / audio duration, cold and
  warm, per-segment times, at the engine's worker thread settings. No threshold; reported.
- **DirectML feasibility** (RX 5700 XT): strict session (`disable_cpu_ep_fallback`), placement
  from the profiler, adapter identity checked, SNR ≥ 40 dB against CPU, real-time factor. Any
  node that cannot be placed, a parity failure or a driver reset means **CPU only**, reported
  with the reason. DirectML is never reported from the provider list alone.
- Re-sum error ‖mix − Σ stems‖/‖mix‖ per file; proposed ceiling −20 dB.

### 3.5 Peak RAM and VRAM

- Worker peak RSS and peak commit from the Job Object accounting; VRAM from the PDH GPU-memory
  counters of the verified adapter, sampled during the run.
- Files: 1 minute and 10 minutes (development tracks concatenated). **Pass:** within the 4 GiB
  worker limit and the 6.5 GiB VRAM budget, and peak RSS at 10 minutes at most 10% above
  1 minute (memory does not grow with duration).

### 3.6 Cancellation and failure behaviour

Through the real worker process, on CPU and on DirectML if it is viable:
- Cancel at about 25% and 75%: the job ends as cancelled within one segment plus
  `cancel_grace_s`; no stem is promoted; temporary files are gone; VRAM returns to the idle
  level; the next job runs.
- Forced kill, worker crash, timeout and memory limit: same expectations as the other job
  kinds. Progress is monotonic and reported at least once per segment.

### 3.7 Reporting

Results go to `docs/EVALUATION.md`, development and quality sets apart, synthetic apart from
any real audio, failures recorded as failures. Every exported file and stem from this model
carries the research-only marking and the publishing block.

### 3.8 Real recordings (added 2026-11-14)

`tools/research_separation.py` runs the same separator on the owner's own 44.1 kHz recordings
in a real worker, outside any project.
- **Mix only:** processing time, memory, levels, re-sum error and a listening page. No
  accuracy number is produced or implied.
- **Mix plus isolated reference stems** (same start and length as the mix): SDR, SI-SDR,
  1 s-window median, lag within +/-50 ms and a projection-based leakage figure per stem pair,
  as in 3.2 and 3.3, plus listening. BabySlakh results say nothing about these.
- Outputs carry the research-only notice, are listed in `research/ledger.jsonl` and are refused
  by the import step. The list recognises only the exact files; it guards against mistakes.

## 4. Order of work after approval

1. A1 + A2: export (transformer core to ONNX, STFT/iSTFT in NumPy), parity (§3.4).
2. CPU timing and memory on generated audio (no dataset needed).
3. DirectML feasibility.
4. A3: development set choices, then the quality set once.
5. Report; delete the export venv; keep the pinned files.
