# Models: installed and candidates

Nothing in this file is downloaded automatically. Downloads need explicit approval
(CLAUDE.md, ADR-0001); weights live in `%LOCALAPPDATA%\X-Sample\models`, never in Git.

## Installed (from verified local files)

| Model | Use | Weights license | Files | Notes |
|---|---|---|---|---|
| Beat This! small0 (CPJKU) | beats, downbeats | MIT (code + weights); some training audio copyrighted / limited CC | 2 ONNX exports, 12.1 + 10.4 MB, SHA-256 pinned in `beat_model.PINNED` | ADR-0012. Trained on GuitarSet (+15 sets), GTZAN held out. |
| CREMA chord model (McFee & Bello 2017), bmcfee/crema d46b867 — **experimental, opt-in** | chords (+ key evidence) | **BSD-2-Clause** (weights in the repository) | 1 ONNX export rebuilt from `model.h5` without TensorFlow, 2.1 MB, SHA-256 pinned in `chord_model.PINNED`; `model.h5` SHA-256 `08b80e5b…a235` | ADR-0014. CPU only. Off unless `--chord-engine crema`. Trained on Isophonics, Billboard, RWC-Pop, uspop2002 annotations. Accuracy: `docs/EVALUATION.md` (0.70 chord target not met on held-out data). |
| PANNs MobileNetV1 (Kong et al.) | instrument, vocal and genre tags | **CC BY 4.0** (weights, Zenodo 3987831); code MIT (`audioset_tagging_cnn` d2f4b8c); torchlibrosa 0.1.0 MIT (export only) | 1 ONNX export, 19.4 MB, SHA-256 pinned in `tagger.PINNED`; checkpoint SHA-256 `5f1d0943…271f` | ADR-0013. Trained on AudioSet (YouTube audio; labels CC BY 4.0). Accuracy and limits: `docs/EVALUATION.md`. |
| ACE-Step 1.5 (turbo, base, 5 Hz language model, VAE, Qwen3 text encoder), GGUF Q8 — run by acestep.cpp `603e682` on Vulkan or CPU | music from text, instrument and vocal stems, transformation, reference, lyrics | **MIT** (code and weights as published; training data per the authors, not independently verified) | 5 GGUF files, 8.2 GB, SHA-256 pinned in `generation/runtime.py` `PINNED` | ADR-0025. Sizes, hashes, measurements and limits: `docs/GENERATION.md`. |
| GeneralUser GS SoundFont (`684543d`), played by FluidSynth 2.6.2 | arranger instrument parts (not a neural model) | GeneralUser GS License v2.0 (commercial music allowed); FluidSynth LGPL-2.1, run as a separate program | 1 SF2, 30.8 MB, SHA-256 pinned (`SOUNDFONT_PINNED`) | ADR-0025. |
| Qwen3-4B-Instruct-2507, Q4_K_M GGUF (lmstudio-community, revision `4edb920`), run by llama.cpp `b12435` (official Windows Vulkan build) on Vulkan or CPU | the assistant: turns a request into actions from a fixed list (no audio) | **Apache-2.0** (weights as published by Qwen); llama.cpp MIT | 1 GGUF, 2,497,280,448 bytes, SHA-256 `8cdb57cb…41fc`; runtime zip 38,295,673 bytes, SHA-256 `b7738d84…f6eb`; both pinned in `assistant/llm.py` `PINNED` | ADR-0028. About 10 s per request on the RX 5700 XT (Vulkan, all layers), about 21 s on the CPU. Installed with `tools/install_assistant.py`. |
| Whisper large-v3-turbo, ggml Q5_0 (`ggml-large-v3-turbo-q5_0.bin`, ggerganov/whisper.cpp revision `5359861`), run by whisper.cpp `b5454` (v1.9.5, official Windows x64 CPU build) | **evaluation only**: do the sung words match the lyrics (`engine/tools/eval_asr.py`); not used by the engine | **MIT** (weights and runtime) | model 574,041,195 bytes, SHA-256 `39422170…ffa7e2`; runtime zip 8,928,640 bytes, SHA-256 `6ba69e34…816ccb`; pinned in `tools/eval_asr.py` | Approved 2026-11-17. CPU: real-time factor 0.65, peak 840 MB. Results in docs/V030.md Phase 4. |

No separation model is installed for normal editing: none has cleared rights
(`docs/SEPARATION_LICENSES.md`).

### Attribution (CC BY 4.0)

PANNs MobileNetV1 weights: Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, M. D. Plumbley,
"PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition", IEEE/ACM
TASLP 28 (2020), 2880–2894. File `MobileNetV1_mAP=0.389.pth` from
https://zenodo.org/records/3987831, licensed CC BY 4.0; converted to ONNX (graph after the
log-mel front end) without changing the weights. The same text is shipped with every analysis
result (`tagger.license`, `tagger.attribution`). Redistributing the ONNX file with the
application requires keeping this attribution and the license notice.

## Candidates for genre, instrument and vocal detection (research 2026-10-29)

Priority classes: R&B, piano, violin, saxophone; broad genre and instrument coverage kept.
AudioSet's ontology covers all three tasks in one model, for example genres "Rhythm and
blues", "Soul music", "Funk", "Jazz", "Classical music", "Pop music", "Hip hop music";
instruments "Piano", "Violin, fiddle", "Saxophone", "Guitar", "Drum kit", "Bass guitar";
vocals "Singing", "Male singing", "Female singing", "Speech". AudioSet labels are CC BY 4.0;
the training audio is YouTube content (the same kind of caveat as Beat This!).

| Candidate | Weights license | Download | AudioSet mAP | Runtime path | Verdict |
|---|---|---|---|---|---|
| PANNs MobileNetV1 (Kong et al. 2020), Zenodo 3987831 | **CC BY 4.0** (attribution); code MIT | 23.6 MB | 0.389 | PyTorch → ONNX in the isolated export venv; 32 kHz log-mel front end re-implemented in NumPy | **Installed** (approved 2026-10-29, ADR-0013) |
| PANNs Cnn14, same record | **CC BY 4.0** | 327 MB | 0.431 | same | Not approved; candidate if MobileNetV1's recall is not enough |
| YAMNet (Google) | **Apache-2.0** (TensorFlow Model Garden; confirmed on the audioset-users list, Kaggle card not checked directly) | ~15 MB Keras H5 | ~0.31 | needs TensorFlow (Keras 2) in a temporary venv for a TF → ONNX conversion | Usable, lower accuracy, heavier conversion |
| EfficientAT mn10_as / dymn10_as (Schmid et al.) | repository MIT; **weights' license not stated** in the release | ~20 / 40 MB | 0.471 / 0.477 | PyTorch → ONNX | **Unresolved**: best accuracy per size, but not downloaded until the author confirms the weights' license |
| Essentia / MTG models (Discogs-EffNet genres, MTG-Jamendo instruments, voice/instrumental) | **CC BY-NC-SA 4.0** | small | — | TF / ONNX | **Excluded**: non-commercial (proprietary license on request) |
| LAION-CLAP music checkpoints (zero-shot genre) | not checked in detail | ~0.6–2 GB | — | — | Too large for a first step |

Expected cost on the reference machine (to be measured, not claimed): MobileNet-class
taggers are about 0.5 GMAC per second of audio, i.e. well under a second for a 3-minute
piece on CPU. DirectML would be verified with the same strict, profiled parity check as
ADR-0012.

### Evaluation plan (independent of the model's training data)

- **Instruments:** BabySlakh/Slakh metadata (per-track instrument classes from MIDI:
  piano, strings, reeds incl. sax, brass, guitar, bass, drums); MusicNet (piano, violin);
  GuitarSet (guitar). None of these are AudioSet clips. Per-class precision/recall and the
  threshold used are reported, as the v0.2.0 acceptance criteria require.
- **Genre:** GuitarSet styles (funk, jazz, rock, bossa nova, singer-songwriter) and MusicNet
  (classical) only give coarse labels; R&B needs a licensed, labelled held-out set (none
  approved yet). Results are reported per class with their sample sizes.
- **Vocals:** none of the current subsets contain singing. The tagger reports singing,
  rapping and speech, but only their false-positive rate on instrumental audio is measured;
  recall needs a licensed set with singing (not approved yet).

Results of this plan (2026-10-29) are in `docs/EVALUATION.md`.

### Held-out beat evaluation data

Beat This! was trained on ASAP, Ballroom, Beatles, Candombe, Filosax, Groove MIDI,
GuitarSet, Hainsworth, Harmonix, HJDB, JAAH, RWC, Simac, SMC and TapCorrect (GTZAN is its
test set; GTZAN has no clear license and is not used). Held-out, commercially licensed
options:

- **BabySlakh, complete** (CC BY 4.0, Zenodo 4603870): fetched 2026-10-29 with approval —
  the 883 MB archive was streamed and verified (MD5), keeping mixes, MIDI and metadata of all
  20 tracks (152 MB).
- **MusicNet, more recordings** (CC BY 4.0): 11.1 GB archive, streamed prefix only (we hold
  400 MB / 10 recordings). Its beat references follow the notated beat (eighths in compound
  meters), so it measures metrical-level agreement with the score as much as tracking.

## Accuracy candidates — key, chords, beats, vocals, R&B (research 2026-10-29)

Context: the accuracy investigation in `docs/EVALUATION.md` ("Accuracy investigation"). Nothing
below has been downloaded. Licenses were read from the projects' own pages where stated;
entries marked *unverified* need checking before any approval.

### Models

| Candidate | Task | License | Training data (provenance) | Download / runtime | Fits Windows + 3700X + RX 5700 XT? | Expected benefit / limits | Independent of our eval data? |
|---|---|---|---|---|---|---|---|
| Beat This! **final0** (CPJKU) | beats, downbeats | MIT (code + weights, same as small0) | same 16 sets as small0 (incl. GuitarSet, Harmonix, RWC; YouTube/commercial audio in some) | ~80 MB (20.3 M params) checkpoint → ONNX via the existing isolated export | Yes: same graph family as small0, same verification path; several times the compute per chunk (to be measured) | The paper reports a somewhat higher GTZAN F for the full model than for the small one; may close part of the 0.74 → 0.85 held-out beat gap. Does not address metrical level (2:3) by itself | MusicNet, BabySlakh: yes. GuitarSet: no |
| CREMA chord model (McFee & Bello 2017), bmcfee/crema@d46b867 | chords: 170-class tag (12 roots × 14 qualities + N, X), root, bass, pitches | **BSD-2-Clause** (repository LICENSE; the weights are committed in the repository, no separate license) — verified 2026-10-29 | Isophonics, Billboard, RWC-Pop, uspop2002 (~1200 commercial pop/rock tracks; annotations only) | 6.4 MB Keras 2.2.2 HDF5; rebuilt without TensorFlow as a 2.1 MB ONNX graph (TensorFlow and numba DLLs are blocked by Application Control here); front end = harmonic CQT (needs a NumPy re-implementation) | **Integrated as experimental opt-in** (ADR-0014): CPU 0.2 s / 10 min (+3.5 s NumPy HCQT incl. decode); DirectML strict and fallback-free but 45 s / 10 min (sequential GRU) → CPU only | GuitarSet maj/min 0.43 → 0.62 (held-out player), synthetic 0.86 → 0.94, Winterreise 0.67 → 0.68; frame-level boundaries | GuitarSet, Winterreise, synthetic: yes |
| BTC (Park et al., ISMIR 2019) | chords (majmin or 170 classes) | code MIT; **weights' license not stated** upstream (a third-party conversion is CC BY-NC-SA) | Isophonics, Robbie Williams, UsPop2002 | ~12 MB *unverified*; PyTorch → ONNX | Yes (transformer, small) | Similar to CREMA; bidirectional attention gives stable segments | GuitarSet: yes. **Blocked until the weights' license is confirmed** |
| NNLS-chroma-style front end (Mauch & Dixon 2010), re-implemented | chroma for key/chords | algorithm (paper); the Vamp plugin is GPL — do not copy code | none (no training) | no download; NumPy | Yes | Tuning estimation, log-frequency spectrogram, note-salience by NNLS against harmonic templates — reduces partials and fixed resonances leaking into chroma. Moderate effort; gains uncertain | n/a |
| madmom / Essentia chord, key, beat models | — | **non-commercial** (CC BY-NC-SA) | — | — | — | **Excluded** | — |

### Datasets

| Dataset | Content | License / commercial use | Size, selective fetch | What it would validate | Independence |
|---|---|---|---|---|---|
| **Schubert Winterreise** v2.1 (Zenodo 10839767) | 24 songs; **baritone + piano** | dataset and annotations CC BY 3.0; **HU33 audio Public Domain Mark**; **SC06 audio: README says CC BY 3.0 but its license file says CC BY-NC-ND 3.0 → not used** | **Fetched 2026-10-29 (approved)**: HU33 only, 175 MB by range requests | singing (measured, see EVALUATION.md), piano, key, chords, downbeats | independent of all models in use; Classical Lied, one 1933 recording — not R&B |
| **OpenMIC-2018** (Zenodo 1432913) | 20,000 × 10 s FMA excerpts, crowd labels for 20 instruments incl. **voice, saxophone, piano, violin** | CC BY 4.0 (dataset); audio under each track's CC license (some NC) | one 2.4–2.6 GB `.tgz` (gzip: streamed from the start only) | instrument and **voice** recall/precision on produced, mixed music; genre via FMA metadata (incl. Soul-RnB) | FMA audio is not AudioSet; YouTube re-uploads cannot be ruled out |
| FMA metadata + Soul-RnB subset | genre labels from uploaders; Soul-RnB is a top-level FMA genre | metadata CC BY 4.0; audio per-track CC (filter to commercial-compatible licenses) | `fma_metadata.zip` (~342 MB) + selected tracks from `fma_large`/`fma_full` zips by range request | **R&B genre** precision/recall (noisy, uploader-assigned labels) | as above |
| Medley-solos-DB 1.2 (Zenodo 3464194) | 3 s solo clips: piano, violin, tenor sax, **female singer**, … | CC BY 4.0 | one 7.9 GB `.tar.gz`, no selective fetch | solo instrument / singing recall (not mixtures) | derived from MedleyDB (some tracks may be on YouTube) |
| GuitarSet **hex-pickup mix** audio | the same 48 takes we hold, recorded via pickup instead of the mic | CC BY 4.0 | range-fetch from `audio_mono-pickup_mix.zip` | separates the mic/body-resonance bias from the analyzer (see EVALUATION) | same items — diagnostic only, not new evidence |
| Harmonix Set, GTZAN, Isophonics, Billboard, MUSDB18, MedleyDB, MoisesDB, IRMAS | — | audio copyrighted, no clear license, or non-commercial | — | — | Harmonix and others are also in Beat This!'s training set. **Not proposed** |

## v1.0.0 candidates (research 2026-11-04, nothing downloaded)

Context: `docs/V1_PLAN.md` §4. Licenses below come from memory of the projects' published terms. **Every entry is *unverified* until its license file has been read again at approval time.** Commercial use matters because the output is meant for a monetized channel (requirement 14).

| Need | Candidate | License (to verify) | Size / runtime | Fit on the reference machine | Verdict |
|---|---|---|---|---|---|
| Separation | HTDemucs / htdemucs_ft (Meta, `demucs` repo) | Code MIT. **Weights: license unclear** (maintainer, 2026-11: "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose"; the 6-source variant "likely" CC-NC-BY). Spike: `docs/SEPARATION_SPIKE.md` §2 | ~80 MB (ft: 4 × ~80 MB); PyTorch → ONNX in an isolated venv, STFT/iSTFT in NumPy outside the graph | Transformer + conv; DirectML expected to work but unmeasured; CPU is the reference | **Technically recommended; the weights license is an open owner decision** (week-1 spike) |
| Separation | BS-/Mel-Band RoFormer community checkpoints | code MIT; weights vary, often unstated | 100–600 MB | heavier attention | Blocked until weight licenses are clear |
| Separation | UVR MDX-Net / "karaoke" (lead vs backing vocals) | varies per model | ~30–60 MB ONNX | ONNX available | Possible for vocal layers; per-model license check |
| Stretch / pitch | Signalsmith Stretch (C++), Python binding | MIT (library); binding to verify | small native lib | CPU | **Recommended** |
| Stretch / pitch | Rubber Band | GPL-2.0 or commercial | — | CPU | Excluded unless the GPL or commercial terms are accepted |
| Note transcription | Basic Pitch (Spotify) | Apache-2.0 (ships ONNX) | ~1 MB model | CPU/DirectML | **Recommended** |
| Vocal F0 | RMVPE / torchcrepe / FCPE | MIT (to verify each) | 10–200 MB | CPU/DirectML | Candidate |
| Instrument rendering | FluidSynth + GeneralUser GS / FluidR3_GM SoundFonts | LGPL-2.1 (dynamic link); SoundFonts: permissive / MIT (to verify) | DLL + 30–150 MB SF2 | CPU | **Recommended** |
| Language model (agent, lyric rewriting) | Phi-4-mini-instruct, ONNX int4 DirectML (onnxruntime-genai-directml) | MIT | ~2.5 GB | fits 8 GB; **package may conflict with `onnxruntime-directml` (same module) — verify before approval** | **Recommended first** |
| Language model | Qwen2.5-7B / Qwen3-8B Instruct GGUF Q4 via llama.cpp (Vulkan) | Apache-2.0 / llama.cpp MIT | ~4.7–5 GB | Vulkan on RDNA1 to measure; first native Vulkan runner (ADR-0003) | Fallback |
| ASR / lyrics | Whisper large-v3-turbo / small via whisper.cpp | MIT (weights and code) | 0.5–1.6 GB | Vulkan/CPU | **Recommended**; accuracy on singing unknown |
| ASR alignment | wav2vec2 CTC (English, e.g. base-960h) | Apache-2.0 | ~360 MB | CPU | Candidate; MMS aligner excluded (CC BY-NC) |
| Generative audio | Stable Audio Open Small / 1.0 | Stability AI Community License (commercial below a revenue threshold; gated download) | 341 M / 1.1 B params | DiT + VAE + T5; DirectML unproven; ~11 s / 47 s context; no vocals | Spike |
| Generative audio | ACE-Step (v1 3.5 B; check newer releases) | Apache-2.0 | ~7 GB+ bf16 | CUDA-first; DirectML/RDNA1 export unproven; may not fit 8 GB | Spike; **high risk** |
| Generative audio | MusicGen / AudioGen | weights CC BY-NC 4.0 | — | — | **Excluded** (non-commercial) |
| Generative audio | YuE | Apache-2.0 | 7 B + 1 B | far too slow on this hardware | Not proposed |
| Symbolic generation | Anticipatory Music Transformer | Apache-2.0 | ~360 M | CPU/DirectML | Optional for the MIDI-first arranger |
| Singing synthesis | DiffSinger / OpenUtau voicebanks | Apache-2.0 code; voicebank licenses vary | — | — | Spike; consent and voicebank license required |
| Voice conversion | RVC-class | MIT code; base models' training provenance unclear | — | — | Spike; **license and consent risk** |
| Voice conversion | Seed-VC | GPL-3.0 (to verify) | — | — | Copyleft concern |
| Evaluation | MS-CLAP (text–audio score) | MIT (to verify) | ~0.7 GB | CPU/DirectML | Candidate, weak evidence only |

### Approvals requested for weeks 0–1 (nothing fetched yet)

1. HTDemucs `htdemucs` checkpoint (~80 MB), plus a temporary export venv with torch CPU and `demucs` (as for ADR-0012).
2. BabySlakh stems: a re-fetch of the 883 MB CC BY 4.0 archive, keeping the stems, to measure SDR.
3. A Signalsmith Stretch binding (new engine dependency).
4. FluidSynth (DLL + Python binding, new dependency) and one SoundFont (GeneralUser GS or FluidR3_GM).
5. Basic Pitch (Apache-2.0 ONNX model file).
6. LLM spike: Phi-4-mini int4 DirectML (~2.5 GB) with `onnxruntime-genai-directml` in an **isolated** venv first, to check the conflict; or Qwen2.5-7B Q4 GGUF + llama.cpp Vulkan binary.
7. Generative-audio spike: Stable Audio Open Small (gated; license acceptance needed) and/or ACE-Step, in an isolated venv; results only, no integration without an ADR.
8. Optional, later: Whisper weights + whisper.cpp; a licensed evaluation set with sung lyrics and with R&B labels (none identified yet with a commercial-compatible license).
