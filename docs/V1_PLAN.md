# X-Sample v1.0.0 — audit and plan (proposed 2026-11-04, awaiting approval)

Target release: **2027-01-31**. Source: the v1.0.0 brief ("Complete Music Understanding and
Autonomous Editing", 2026-11-04). This document records the audit of the repository against
that brief, the dependency map, model candidates, the critical path, the smallest end-to-end
system to test first, and what cannot be guaranteed. The dated weekly schedule and acceptance
criteria are in `docs/ROADMAP.md` ("Schedule to v1.0.0"). Model details are in
`docs/MODELS.md` ("v1.0.0 candidates"). Proposed architecture decisions are ADR-0015 to
ADR-0018 in `docs/DECISIONS.md`.

Nothing in this plan has been downloaded, installed or committed. Every model, dataset and
new dependency named here needs explicit approval first.

## 1. Where the repository stands (2026-11-04, branch `dev/v0.2.0` at `c8e397e`)

- **Released:** v0.1.0 (Phase 0 + Phase 1). It covers the engine, security, jobs and workers,
  CPU/DirectML runtime, projects, import, recording, waveform, trim/slice, export and e2e
  tests.
- **In progress:** v0.2.0 (analysis). The DSP analyzers, Beat This!, PANNs and the opt-in
  CREMA chord engine are built and tested. The CREMA integration was committed on
  `dev/v0.2.0` on 2026-11-05. Its last full run had engine pytest 286 passed and GPU 11 passed, and the e2e
  suite also passed. The v0.2.0 accuracy targets are **not met**:
  - held-out beat F: 0.74 against a target of 0.85
  - Acc2: 0.70 against a target of 95 %
  - GuitarSet key: 0.56 against 0.80
  - GuitarSet chords: 0.58 against 0.70
  - singing and R&B are not validated
- **Code size:** about 10.8 k lines of engine source and 286 engine tests.
- **No generative model, separation model, ASR model or language model exists in the
  repository.**

## 2. Audit against the brief

Legend: **Done** = built and tested on real audio where relevant. **Partial** = built, but
incomplete or below target. **Missing** = nothing built. **Uncertain** = no local model with a
suitable license is known to work on the reference machine with useful quality; it needs a
feasibility spike before it can be promised.

### 2.1 Complete sample analysis (brief §1)

| Item | Status | What exists / what is needed |
|---|---|---|
| Primary genre, subgenres, genre changes | Partial | PANNs per-window genre scores (5 s resolution). No genre passes the evidence rule, so genres are shown as uncertain at most. No labelled R&B set. Subgenres are limited to AudioSet's ontology. |
| Instruments, roles, entry/exit times | Partial | PANNs instrument tags with activity regions. Piano, violin and guitar are validated; recall on multi-instrument mixes is low. Roles (lead, accompaniment, bass) are missing; per-stem tagging after separation would help. |
| Lead/backing vocals, harmonies, ad-libs, layers | Partial / **Uncertain** | Vocal presence and activity (singing recall is not validated). No open, commercially licensed model is known that separates lead from backing vocals or detects ad-libs reliably. |
| Lyrics, language, word timestamps, vocal sections | Missing / **Uncertain** | Needs ASR (Whisper class) on separated vocals plus alignment. Sung-lyric accuracy is unknown, and Whisper can hallucinate text. |
| Vocal characteristics, techniques, pitch | Partial | Melody F0 with vibrato and articulation (DSP, on the mix). Vocal F0 on a separated stem is missing. Technique labels (belt, falsetto, breathy) are Uncertain: no validated model. |
| BPM, beats, downbeats, meter, groove | Partial | Built and correctable. Below the accuracy targets on held-out audio. |
| Key, scales, chords, progressions, modulations | Partial | Global and local keys, chords and harmonic rhythm, with corrections. Below the targets. Scales beyond major/minor (modes) are missing. |
| Melody, bass line, rhythm, harmonic structure | Partial | DSP melody and bass on the mix. Polyphonic transcription to notes/MIDI per stem is missing (Basic Pitch candidate). |
| Sections, transitions, intro/outro, arrangement | Partial | DSP sections and boundary measurements. Semantic labels (verse, chorus) are not validated. |
| Effects: reverb, delay, distortion, spatial | Missing / **Uncertain** | Only DSP estimates are possible: decay/RT60 proxy, echo autocorrelation, harmonic distortion indicators, stereo width. No validated model. These would be reported as estimates. |
| Loudness, dynamics, stereo balance, spectrum, mastering | Partial | There is a loudness curve and a dynamic range figure. Missing: BS.1770 LUFS, true peak, LRA, correlation/width, spectral balance and crest factor. Pure DSP, low risk. |
| Silence, clipping, artifacts, quality issues | Partial | Boundary clicks/steps are measured, and recording warns about clipping. Missing: whole-file clipping runs, silence, DC offset, dropouts, phase problems and separation artifacts. DSP, low risk. |
| Editable, timestamped display; confirmed / uncertain / unavailable | Partial | The Analysis panel already has corrections and these three states. New fields need the same treatment. |

### 2.2 Complete music editing (brief §2)

| Item | Status | Notes |
|---|---|---|
| Nondestructive, reversible, project-aware edits | Partial | Nondestructive manifest, edit log in `history`. **Undo/redo and project versions are missing.** |
| Change BPM or key | Missing | Needs time-stretch and pitch-shift per stem, non-unity time maps (currently rejected) and a stretch library. DSP, low-to-medium risk. |
| Remove an instrument or vocals; keep selected elements | Missing | Needs separation (v0.3.0). Quality is bounded by the separator. |
| Replace guitar with piano/violin; add instruments or harmonies | Missing | A MIDI-first path is feasible: transcribe the stem, then re-voice and render with a local instrument. Natural-sounding orchestral timbre is limited by the sound library. |
| Replace a drum pattern while keeping the groove | Missing | Feasible with DSP plus samples: transfer onsets, microtiming and swing from the analysis onto a new pattern rendered from a drum kit. |
| Change the chord progression | Missing | Generated or re-rendered parts follow new chords easily. Re-harmonizing *existing* audio is limited to pitch-shifting segments, which has quality limits. |
| Change the genre to R&B | Missing / **Uncertain** | A MIDI-first re-arrangement is feasible: keep the vocal, regenerate drums, bass and keys in a genre template. A *generative audio* transformation depends on the model spike (§4). |
| Change the lead singer | Missing / **Uncertain** | Needs voice conversion or singing synthesis. No suitably licensed model has been verified. Consent is required. |
| Rewrite lyrics while keeping the melody | Missing / **Uncertain** | The text side (local LLM with syllable and rhyme checks) is feasible. *Singing* the new text in the original voice is uncertain (as above). |
| Natural intros, outros, transitions | Missing | DSP repairs are feasible (requirement 13). A MIDI-first generated intro/outro is feasible. A generated-audio version depends on the spike. |

### 2.3 Fidelity slider (brief §3)

**Missing.** The roadmap's v0.8.0 had per-operation strength and wet/dry only. The proposed
design (ADR-0016):

- A global setting from 10 % to 100 %.
- Seven per-element preservation weights: melody, rhythm/tempo, harmony, timbre, vocals,
  structure and overall identity.
- Explicit changes override preservation of the elements being changed.
- Each tool maps the weights to its own parameters.
- Tests check that the *measured* preservation metrics move monotonically with the setting.
- The value is labelled a "preservation setting", never a measured similarity percentage.

### 2.4 Autonomous conversational agent (brief §4)

**Missing.** It needs:

- a typed tool registry over the existing job kinds
- a request schema
- a dependency-aware planner
- an executor on the job manager
- the evaluator (§2.5)
- a bounded refinement loop
- a conversation and plan history stored in the project
- an approval policy
- a local language model for interpretation

The existing pieces it builds on are the job manager, worker isolation, budgets, cancellation,
`ProjectService.edit` and the edit log. Proposed design: ADR-0015.

### 2.5 Automated evaluation and QA (brief §5)

**Missing as a product feature.** The offline evaluation tools (`bench_synthetic.py`,
`eval_real_audio.py`) and the analyzers already exist and are reused. The proposed harness
(ADR-0017):

- **Re-analysis of the result:** beat grid, key/chords, loudness, true peak, clipping, clicks
  at joins, null tests on protected stems, preservation metrics, and WER of re-transcribed
  lyrics where ASR exists.
- **Listening review:** a blind A/B listening step whose ratings are stored in the project,
  used for criteria without a meaningful automatic metric.

Prompt adherence can be checked automatically only for measurable targets such as BPM, key,
presence or absence of an instrument, and duration. For subjective targets ("warmer",
"more R&B") it is listening-based; the target-genre tag score is weak evidence only.

### 2.6 Fully local operation (brief §6)

**Partial.** Everything runs locally: CPU is the reference backend, DirectML is used only after
strict, profiled verification, and RAM/VRAM budgets are enforced. Gaps:

- Large models (an LLM, a generator) need a model-swapping orchestrator. There is one GPU job
  at a time and models load per job.
- No native Vulkan runner exists yet. llama.cpp or whisper.cpp would be the first
  (ADR-0003 anticipated this).

### 2.7 Integration and release (brief §7)

| Item | Status | Notes |
|---|---|---|
| Coherent 10 s – 10 min output | Partial | Chunked analysis and rendering are bounded for 10 minutes. Generation does not exist. |
| 10 full videos + 10 Shorts per week | Missing | Needs export to video with a visualizer and Shorts excerpts (requirement 14, items 1 and 4), plus a throughput benchmark. |
| Per-milestone functional, regression, real-audio, performance and limitation reporting | Partial | This exists for v0.1.0 and v0.2.0. The plan keeps it for every milestone. |

## 3. Dependency map

```
v0.2.0 analysis (exists) ─┬─> [A] quality & mastering analysis (DSP) ─────────────┐
                          │                                                        │
separation [S] ───────────┼─> per-stem analysis, transcription [T] ───┐            │
                          │                                           │            │
undo/redo + versions [V] ─┼─> time maps + stretch/pitch [D] ──────────┤            │
                          │                                           v            v
mix/render engine [M] ────┴────────────────────────────────> tool registry + planner [P]
                                                                      │
MIDI render + sound library [R] ──> instrument replace/add [I] ───────┤
                                                                      v
                                                    evaluator [E] <── executor
                                                         │
local LLM interpreter [L] ──> conversational agent [G] <─┘ (bounded retry + report)
                                                         │
                     ┌───────────────────────────────────┼────────────────────────┐
                     v                                   v                        v
   generative audio [X] (spike)         ASR/lyrics [W] -> lyric rewrite   export/video [Y]
   genre transform, intros/outros       singing/voice [Z] (spike)          Shorts, throughput
```

Hard dependencies:

- Most edits need [S], [M] and [V].
- Key and BPM changes need [D].
- The agent [G] needs [P], [E] and [L]. It can start with a deterministic parser instead of
  [L].
- Lyric replacement needs [W] and [Z].
- Generative genre transformation needs [X] (or the MIDI-first fallback through [R] and [I]).

## 4. Local model architectures

Candidates, licenses and fit are listed in `docs/MODELS.md` ("v1.0.0 candidates").
Recommended picks, each subject to approval and a spike on the reference machine:

| Need | Recommended first choice | Fallback | Risk |
|---|---|---|---|
| Separation [S] | HTDemucs (Meta; MIT code, **weights license unclear**, see `docs/SEPARATION_SPIKE.md` §2). Transformer core exported to ONNX; STFT/iSTFT in NumPy outside the graph; DirectML strict + CPU parity, as in ADR-0012. | htdemucs_ft, 4× compute | Medium: export work, VRAM and speed are unmeasured |
| Stretch/pitch [D] | Signalsmith Stretch (MIT, C++) through a Python binding; license to verify | Own NumPy phase vocoder with phase locking (lower quality) | Low–medium |
| Note transcription [T] | Basic Pitch (Spotify, Apache-2.0, ships ONNX) | DSP melody/bass (exists) | Low |
| Instrument rendering [R] | FluidSynth (LGPL-2.1, dynamically linked) + a commercially usable SoundFont (e.g. GeneralUser GS, FluidR3_GM); licenses to verify | A NumPy SF2 sample player | Low; timbre realism is limited |
| Language model [L] | Phi-4-mini-instruct (MIT, 3.8 B) via ONNX Runtime GenAI on DirectML, int4. This fits ADR-0003 adapters, **but its package may conflict with `onnxruntime-directml`, which must be verified first.** | Qwen2.5/Qwen3 7–8 B (Apache-2.0) GGUF via llama.cpp (MIT) with Vulkan, as the first native Vulkan runner | Medium |
| ASR [W] | Whisper large-v3-turbo or small (MIT weights) via whisper.cpp (Vulkan/CPU) on the separated vocal stem; word timestamps; confidence and no-speech filters | CPU only | **High for accuracy** on sung audio |
| Vocal F0 | RMVPE or torchcrepe/FCPE (MIT; to verify) on the vocal stem | DSP melody (exists) | Low |
| Generative audio [X] | Spike over Stable Audio Open Small / 1.0 (Stability AI Community License: commercial use under a revenue threshold, to verify; no vocals; short context) and ACE-Step (Apache-2.0; songs with vocals, repaint/edit; CUDA-first, 3.5 B, 8 GB+ VRAM in bf16 — **DirectML/RDNA1 feasibility unproven**) | MIDI-first arranger [R]+[I] | **High** |
| Singing / voice change [Z] | Spike only: DiffSinger-class synthesis (Apache-2.0 code; voicebank licenses vary) or RVC-class conversion (MIT code; base-model provenance unclear). Consent flow is mandatory. | Not offered | **High** (license and quality) |
| Evaluation embeddings | PANNs (installed) for distribution and identity distances. MS-CLAP (to verify) for text–audio scores, as weak evidence only | — | Medium |

Excluded for a monetized channel: MusicGen and AudioGen (CC BY-NC weights), Essentia/MTG
models (CC BY-NC-SA), madmom models (non-commercial). Rubber Band is excluded unless its GPL
or commercial terms are accepted (FFmpeg's `rubberband` filter links it).

## 5. Critical path to 2027-01-31

About **12 working weeks** remain (2026-11-09 → 2027-01-31). Two of them are reduced by
holidays (weeks of 12-21 and 12-28). One more working day or so is lost to the December PC
migration. The critical path (updated 2026-11-04 for requirement 20) is:

0. **Commit and push the approved work** (week 0). Without it, a clone of the repository on
   the new PC lacks CREMA and all planning documents.
1. **Approvals and spikes** (weeks 0–1): separation, stretch, LLM runtime, generative audio
   feasibility on RDNA1. They run in parallel with step 2 because they mostly wait on
   approved downloads.
2. **Migration readiness (R20)** (weeks 1–3, `docs/MIGRATION.md`):
   - model manifest
   - setup, verify, restore and smoke scripts
   - the `xsample backup` tool
   - acceptance test at level A (week 2) and level B (week 3)
   - **migration gate on 2026-11-29**
3. **[V] undo/versions** (week 2) and **[S] separation** (week 3).
4. **[M] mix/render and [A] quality/mastering analysis** (week 4). **Migration day** falls in
   December, on a date to be set (row M in the roadmap).
5. **[D] time maps and stretch/pitch, [T] transcription, [R] rendering** (week 5).
6. **[P] planner, [E] evaluator, fidelity mapping → end-to-end slice gate on 2026-12-20**
   (week 6).
7. **[L]/[G] conversational agent** (week 7).
8. **[I] instrument replace/add, drum pattern** (week 8). **MIDI-first genre
   transformation, intros/outros, and the go/no-go on generative audio [X] and singing [Z]**
   (week 9).
9. **[W] lyrics and rewrite, fidelity UI, listening review** (week 10).
10. **[Y] export/video, Shorts, throughput benchmark, hardening** (week 11).
11. **Release candidate freeze 2027-01-25, regression and evaluation, release** (week 12).

There is **no slack**. The migration work costs about 1.5 weeks, paid for by moving the E2E
gate to 12-20 and merging the old lyrics and fidelity weeks. At that gate date the fallback
rule applies directly: if the gate slips, or migration day costs more than two days in
weeks 6–8, experimental [X]/[Z] integration leaves the v1.0.0 scope. The release keeps its
date with the reduced scope in §7 rather than slipping.

**R20 status (2026-11-04).** The manifest, the scripts, `xsample doctor/smoke/models/backup`
and their tests were implemented in week 0, ahead of the week 1–2 plan. The level-A
rehearsal has been run (`docs/MIGRATION.md` §9). It was committed on `dev/v0.2.0` on 2026-11-05. Still open:
level B, the upstream rebuild, and the hardware questions. The time saved is not reallocated;
it stays as a buffer for migration day.

**Migration gate (R20, 2026-11-29).** Checks M1–M11 in `docs/MIGRATION.md` §7 must pass at
level A, and at level B if it is approved. A complete, verified backup of private state must
exist. Any failure must be documented with a fix date before the move. Development on the new
PC continues from the SHA recorded in `docs/CHECKPOINTS.md`.

## 6. Smallest complete end-to-end system to test first (gate: 2026-12-20; was 12-13 before R20)

**One prompt, from import to evaluated result, with no generative model except separation:**

> "Make this an instrumental at 92 BPM in A minor, keep the drums, add a piano playing the
> chords, fidelity 80 %."

1. **Import and analyze:** the analysis already exists.
2. **Interpret:** a deterministic, closed-grammar parser turns the prompt into a typed
   `EditRequest`:
   - targets: tempo 92, key A minor, vocals removed, piano added
   - protected: drums
   - fidelity 0.8
3. **Plan:** a DAG of separate → stretch all stems → pitch-shift the harmonic stems → build
   piano MIDI from the (corrected) chords on the beat grid → render → mix → loudness
   normalize.
4. **Execute:** each step is a job on the existing manager, with progress, cancellation and
   budgets.
5. **Evaluate** by re-analyzing the output:
   - tempo within ±1 % of 92
   - key = A minor (or a correction note)
   - beat grid continuous
   - drums: null test against the stretched original stem below a documented level
   - no vocal activity above the uncertain threshold
   - piano onsets on the grid (measured deviation)
   - piano pitch classes inside the chords
   - true peak ≤ −1 dBTP, integrated loudness within ±1 LU of the target
   - no clicks at joins
6. **Refine:** at most one bounded retry per failed check where a fix exists (e.g. limiter
   gain), followed by re-evaluation.
7. **Report:** pass/fail per check with the measured values, what changed and what was kept.
   The result is saved as a new project version that can be undone.

It exercises every architectural layer (analysis, separation, DSP transforms, rendering,
mixing, planner, evaluator, fidelity, history, report). It is testable on synthetic and
licensed real audio, and it needs only three approved additions: HTDemucs, a stretch library
and a SoundFont plus synth. The LLM interpreter replaces the parser in week 6 without changing
anything downstream.

## 7. What cannot yet be guaranteed, and why

These items are in scope, but no one can promise them today. Each will ship only if its spike
and evaluation pass, and otherwise it is documented as a limitation:

1. **Genre transformation as generated audio.**
   - MusicGen's weights are non-commercial.
   - Stable Audio Open has no vocals and a short context (about 11–47 s).
   - ACE-Step targets CUDA, and it is unproven on DirectML/RDNA1 within 8 GB.

   The guaranteed path is MIDI-first re-arrangement around kept stems, which sounds like
   rendered instruments rather than a produced record.
2. **Coherent 10-minute generation.** Generative models have short context windows, so long
   pieces need structure-driven windowed generation and inpainting. Seams and long-range
   coherence must be measured. Edits that keep the source's structure are not affected.
3. **Changing the singer, and singing rewritten lyrics in the same voice.**
   - No voice-conversion or singing-synthesis model has a verified commercial license and
     acceptable quality on this hardware.
   - The legal and consent requirements apply regardless.
4. **Lyrics transcription.** Whisper-class accuracy on sung, mixed and separated vocals is
   unknown. There is no licensed evaluation set with sung lyrics yet, and hallucinated text
   must be filtered. Lyrics will be shown as uncertain unless a confidence rule is met.
5. **Backing vocals, harmonies, ad-libs, singing techniques, and effect parameters** (reverb,
   delay, distortion). There are no validated open models. They can only be reported as DSP
   estimates, marked uncertain.
6. **Analysis accuracy.** The v0.2.0 targets (beat F 0.85, key 0.80, chords 0.70) are not met
   on held-out audio, and every downstream edit inherits these errors. User corrections
   mitigate this.
7. **Subjective prompt adherence** ("more soulful"). There is no objective metric. Results are
   judged by listening review; tag scores are weak evidence.
8. **The fidelity percentage.** It is a control setting, not a calibrated similarity measure.
   Only the monotonic behaviour of measured metrics is tested.
9. **Weekly throughput of 10 videos + 10 Shorts.** This depends on separation and generation
   speed on the RX 5700 XT, which have not been measured. A benchmark in week 11 decides it.
10. **Local LLM planning quality.** 4–8 B models misread requests. This is mitigated by schema
    validation, a deterministic planner, clarifying questions and showing the plan before
    execution, but not eliminated.
11. **The schedule itself.** Six of the original milestones (v0.3.0 → v0.9.0) are compressed
    into twelve weeks.

**Proposed commitment tiers for 2027-01-31:**

- **Guaranteed core:**
  - analysis, including quality/mastering and lyrics marked uncertain
  - separation
  - undo/versions
  - mixing
  - key, BPM and arrangement edits
  - MIDI-first instrument add/replace and drum replacement
  - MIDI-first genre re-arrangement
  - DSP and MIDI intros/outros
  - fidelity controls
  - the conversational agent with an evaluator and honest reports
  - export, video and Shorts
- **Experimental if the spike passes:** generative audio transformation, generated
  intros/outros, singing and voice change, lyric replacement sung in a voice.
- **Not promised:** calibrated similarity percentages, validated genre or vocal-layer
  detection without labelled data.

## 8. Decisions needed before implementation

1. Close v0.2.0 as released with documented accuracy limitations, so it is no longer blocking
   (recommended), or continue accuracy work first. This includes approving or rejecting the
   CREMA checkpoint (ADR-0014), now committed.
2. Accept the commitment tiers in §7, or change them.
3. Accept or amend ADR-0015 to ADR-0018 (agent, fidelity, evaluation, model orchestration).
4. Approve the week 0–1 spikes and their downloads or installs (listed in
   `docs/MODELS.md`, "Approvals requested"). Nothing is fetched before that.
5. Migration (R20, `docs/MIGRATION.md` §10). **Decided 2026-11-04:**
   - assistant files are untracked or ignored, and the rules move to `docs/DEVELOPMENT.md`
   - the new PC's hardware stays configurable until it is confirmed
   - readiness is targeted for 11-29
   - both model restore paths are implemented
   - separate reviewable commits
   - Sandbox prepared but not enabled

   **Still open:**
   - whether the RX 5700 XT stays available for reference GPU tests until 2027-01-31, and
     the new PC's CPU and GPU
   - the migration date
   - approval of a real upstream rebuild (pip downloads)
   - approval to enable Windows Sandbox for the level-B test
   - approval to commit and push the prepared commits
