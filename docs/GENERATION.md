# Generation (ADR-0025)

State on 2026-11-15, measured on the reference machine (Ryzen 7 3700X, 24 GB RAM, Radeon
RX 5700 XT 8 GB, Windows 11). Everything runs on this computer; nothing is uploaded and no
online service is called.

## What works, and how far

| Capability | Status | How |
|---|---|---|
| Complete piece with separate instrument tracks | **Working** | Structured Composition (ADR-0026), see below |
| Music from a description | **Working** | ACE-Step 1.5 turbo, 5 s to 8 min |
| Add an instrument on its own track | **Working** | ACE-Step 1.5 base (`lego`), or the arranger (notes from the analysis, SoundFont) |
| Sung lead / background vocals from lyrics | **Partial** | ACE-Step 1.5 base (`lego`, vocals / backing vocals). Audio is produced and placed; whether the words are sung intelligibly has not been measured or listened to |
| Sung vocals over a Structured Composition | **Working; words right in some takes** (ADR-0029, docs/V030.md Phase 4) | ACE-Step 1.5 base (`lego`, guidance 7) over the piece, lyrics per section, silenced outside them, pitch and placement measured; Whisper (evaluation only) median WER 0.36 over eight seeds, best 0.05 |
| Lyrics from a description | **Partial** | ACE-Step language model. On this GPU its Vulkan output fails the text check and it runs on CPU (about 40 s). Languages can mix in the result |
| Genre / style transformation | **Working** | ACE-Step 1.5 turbo (`cover`, `cover-nofsq`), driven by fidelity |
| Music following a reference | **Working** | same, with the reference as the conditioning audio |
| Fidelity slider (10 to 100 %) | **Working** | see "Fidelity" below; measured to change the result monotonically |
| Stem separation | **Blocked** | no model with cleared weights, commercial-use and training-data rights (`docs/SEPARATION_LICENSES.md`). HTDemucs stays research-only |
| Replace a vocal inside a recording | **Blocked** | needs stem separation |
| Conversational assistant (language model) | **Not built** | requests are read by a fixed parser (`assistant/intent.py`), which says so |

"Working" means: the operation ran on the real acceptance recording through the engine's
routes and worker processes, produced audio of the right length without clipping, silence or
non-finite samples, and the result was placed, edited, saved, reopened and exported. It does
not mean the result sounds good: **nobody has listened to any of these outputs.**

## Engines

**ACE-Step 1.5 through acestep.cpp** (GGML, Vulkan or CPU). Command-line tools `ace-lm`
(language model: lyrics, song plan) and `ace-synth` (text encoder, diffusion transformer,
VAE), started as child processes of a worker. The turbo model (8 steps) does text-to-music,
cover and reference; the base model (50 steps) also writes a single stem over existing audio
(`lego`).

**Arranger + FluidSynth**. `generation/arranger.py` writes a part from the analysis of the
recording (beats, downbeats, chords, key): piano, violin, cello, flute, strings, bass,
guitar, synth, drums. It is rule-based, deterministic for a seed, and rendered by FluidSynth
with the GeneralUser GS SoundFont. It is offered next to ACE-Step because it is fast (1 to
3 s), follows the detected chords exactly and its notes are known; it is not a neural model
and the UI says so.

## Installed files

Checked and installed by `engine/tools/install_generation.py` (report only without
`--install`). The worker verifies every model file against `generation/runtime.py` `PINNED`
before use; the engine downloads nothing.

| File | Size | SHA-256 | License |
|---|---|---|---|
| acestep.cpp, commit `603e68284c34cebb8485dbb4b8cb2549f9cded56`, built from source with `-DGGML_VULKAN=ON` | | | MIT |
| `Qwen3-Embedding-0.6B-Q8_0.gguf` | 784,144,960 | `972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321` | MIT, as published with the GGUF repository (the upstream Qwen3-Embedding model is Apache-2.0) |
| `acestep-5Hz-lm-1.7B-Q8_0.gguf` | 1,975,837,568 | `726f99a82f050b32ebc5c5e36acaa9d7acd06bfe5e579a62b00e0d0d6d0b7ec6` | MIT |
| `acestep-v15-turbo-Q8_0.gguf` | 2,549,528,000 | `288f708a61cfc241013a98a62f98ba331f83fe34d0d3559acdd9b0f6a2f7cd6b` | MIT |
| `acestep-v15-base-Q8_0.gguf` | 2,549,527,936 | `10329f321010cedc3571c24b6371d002ce49238f48be47def4a1c76bf27ee150` | MIT |
| `vae-BF16.gguf` | 337,420,928 | `0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8` | MIT |
| FluidSynth 2.6.2 (`fluidsynth-v2.6.2-win10-x64-cpp11.zip`) | | `808295345d43c9c428f3fa87d29fbf97a9926f356df95559ff2689f3bd4072d7` | LGPL-2.1 (run as a separate program) |
| `GeneralUser-GS.sf2` (repository commit `684543d`) | 32,319,396 | `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe` | GeneralUser GS License v2.0: free for private and commercial music |

Sources: `https://github.com/ServeurpersoCom/acestep.cpp`,
`https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF` (the SHA-256 values are that
repository's LFS object ids), `https://github.com/FluidSynth/fluidsynth`,
`https://github.com/mrbumpy409/GeneralUser-GS`. Total download about 8.2 GB.

License basis: the MIT license files published in the code and weights repositories. What
the ACE-Step models were trained on is the authors' statement and was not independently
verified. Every take records the model, license text and file identity that made it, and an
accepted take keeps that record in the project (`Source.generation`).

## Fidelity

One setting, 10 to 100 %, remembered in the browser and sent with every request.

- **Transform and reference** (ACE-Step conditions on the source for the first
  `audio_cover_strength` fraction of its denoising steps):
  - 75 to 100 %: `cover-nofsq` (source latents used directly, the performance is kept),
    strength 0.55 to 0.80.
  - 10 to 74 %: `cover` (source through the model's code bottleneck: structure and harmony,
    free timbre), strength 0.20 to 1.00.
- **Instrument, arranger**: density of the part (sparse at 85 to 100 %, moving at 50 to
  84 %, busy below) and its level, −(3 + 9·f) dB relative to the recording's RMS.
- **Instrument and vocals, ACE-Step**: the model has no preservation parameter for an added
  stem, and the recording itself is never altered. Fidelity sets the wording of the request
  and the stem's level. The UI states this instead of implying more.
- **Music from a description**: not used.

Measured on the acceptance recording, "R&B" transformation, similarity of the result to the
source (correlation of loudness contour / of chroma; 1 = same, 0 = unrelated):

| Fidelity | Mapping | Loudness contour | Harmony |
|---|---|---|---|
| 40 % | `cover` 0.575 | 0.655 | 0.155 |
| 80 % | `cover-nofsq` 0.60 | 0.794 | 0.578 |
| 100 % | `cover-nofsq` 0.80 | 0.904 | 0.761 |

## Takes

A generation writes `generated/<run id>/take.wav` (project sample rate, 24-bit) and
`take.json` inside the project folder. A take is not part of the project until it is
accepted: accepting imports it as a source with origin `generated` on its own track, placed
where the recording it accompanies starts. From then on it is ordinary project content
(gain, mute, solo, move, split, trim, undo, export). Discarding a take never removes accepted
audio. A cancelled or failed run leaves no folder behind. Manifest format 6 adds
`Source.generation` and `Project.lyrics`; format 1 to 5 projects open unchanged.

Every take is measured (peak, RMS, clipped samples, silent seconds, non-finite blocks) and,
when it has a source, compared with it. Stems are fitted to the recording's length; takes
are peak-limited to −1 dBFS.

## Real-audio acceptance run (2026-11-15)

`engine/tools/accept_generation.py` on `enhanced storm.mp3` (51 s, 48 kHz stereo; the file
was read, never written: its SHA-256 was the same before and after). Report:
`%LOCALAPPDATA%\X-Sample\evaluations\2026-11-15-ai-sprint\run1\report.json`.

| Step | Result | Time | Device |
|---|---|---|---|
| Import, analysis | 115.4 bpm, 4/4, 99 beats, 29 chords, A major | | CPU |
| Stem separation | **Blocked** (licensing) | | |
| Piano, arranger | ok, 51.0 s, no clipping | 2.5 s | CPU |
| Violin, ACE-Step | ok | 64.4 s | Vulkan |
| Violin, arranger | ok | 1.0 s | CPU |
| Piano, ACE-Step | ok | 59.4 s | Vulkan |
| Tracks | recording, piano and violin on separate tracks; gain and timing edited, undo | | |
| Transform to R&B at 80 % / 40 % / 100 % | ok (table above) | 52.4 / 38.8 / 49.9 s | Vulkan |
| Lyrics | ok, 49 lines, sections; English with one Spanish line | about 40 s | CPU (GPU output failed its check) |
| Lead vocals | ok | 58.9 s | Vulkan |
| Background vocals | ok | 58.9 s | Vulkan |
| Music from a description, 30 s | ok | 20.1 s | Vulkan |
| Music following the reference, 30 s | ok | 25.2 s | Vulkan |
| Save, close, reopen | identical, 5 generated sources, provenance kept, no issues | | |
| Export | first mix clipped (470 samples); track gains lowered 4.4 dB; final peak −2.6 dBFS, 0 clipped | | |

Tagger evidence (PANNs mean scores; an indication, not a verdict): arranger piano "Piano"
0.50; arranger violin "Violin" 0.85; ACE-Step violin "Violin" 0.17; **ACE-Step piano "Organ"
0.15, "Piano" 0.05** (the requested instrument is not what the tagger hears); background
vocals "Singing" 0.24; **lead vocals "Speech" 0.35, "Singing" 0.09** (closer to speech than
singing for the tagger); text-to-music piano "Piano" 0.57.

## Performance on the reference machine

| Operation | Vulkan (RX 5700 XT) | CPU |
|---|---|---|
| Text-to-music, 30 s (turbo) | 20 to 23 s (diffusion 3.1 s, VAE decode 11.8 s) | 70.8 s |
| Text-to-music, 10 s | 8.7 s | not measured |
| Stem over 51 s of audio (base, 50 steps) | 59 to 64 s | not measured |
| Transformation of 51 s (turbo) | 39 to 52 s | not measured |
| Language model (lyrics) | fails its text check | about 40 s |
| Arranger, 51 s | | 1 to 3 s |

Vulkan and CPU with the same seed give the same music within numerical tolerance (waveform
correlation 0.895, log-spectrogram correlation 0.979). Cancelling a running generation took
0.3 s in the test and left no files. Peak RAM and VRAM of a generation were **not measured**;
generation jobs run with a 12 GiB worker memory limit and one GPU job at a time.

## Known problems

- `ace-lm` on Vulkan writes garbage with flash attention on this GPU. It always runs with
  `--no-fa`, its text is checked, and it falls back to CPU; in the acceptance run and the
  test the lyrics request fell back every time.
- The language model's song plan often has a different length than requested; such plans are
  discarded and the take says so.
- ACE-Step chooses what an instrument stem sounds like; "piano" may come out as another
  keyboard. The arranger gives the named instrument.
- Vocal intelligibility, lyric adherence, pitch and timing against the recording are not
  measured.
- Generation is limited to 8 minutes per request; there is no continuation or repainting of
  a region in the UI.
- Not built in this sprint: pan, fades and crossfades, EQ, reverb, delay, compression.

## Tests

- `uv run pytest tests/test_generation.py`: arranger, MIDI, fidelity mapping, take
  measurement, routes without a model (nothing claimed, starts refused), take lifecycle,
  format 6 and older formats, intent parser. No model needed.
- `uv run pytest -m generation`: real inference through the engine with the installed
  runtimes: arranger through a worker, text-to-music, cancellation with cleanup, lyrics.
- `ui/tests/e2e/generation.spec.ts`: the studio without a model, fidelity, the ask box, the
  take workflow with a take written by the test.
- `uv run python tools/accept_generation.py --audio <file> --out <folder>`: the real-audio
  run above.

## Real UI walkthrough (2026-11-15)

A scripted browser session against an engine with the installed models (not part of the e2e
suite; log and screenshots in
`%LOCALAPPDATA%\X-Sample\evaluations\2026-11-15-ai-sprint\ui-run\`), using the same recording:
import, analysis (beat model on DirectML), arranger piano from the AI studio (take after
2.4 s), listen, add to the Editor (2 clips), the ask box with "Turn this recording into
cinematic orchestral at 60% fidelity" (request shown, started with Start, estimate 38 s, take
after 39 s on Vulkan, loudness contour 0.63 and harmony 0.27 against the source), add to the
Editor (3 clips). No console error and no request left 127.0.0.1. The walkthrough found two
defects, both fixed: the fidelity phrase stayed in the transformation prompt, and Create
showed "Generation unavailable" until the engine had answered (it now shows "Checking…").

## Limits of the file check

A passed SHA-256 check of a model file is remembered next to it (`<file>.verified.json`,
keyed by size and modification time) so that 8 GB are not hashed for every generation. It
detects a replaced or damaged download, not a deliberate edit that also restores the
timestamp or rewrites the stamp: someone who can write to the data folder is trusted.
`tools/install_generation.py` always hashes the full files.

## Language model reliability (2026-11-15, later)

Repeating the lyrics test showed that the language model's CPU output also fails the text
check about one time in three (2 of 6 runs), which failed the whole lyrics job. The model is
now asked up to three times on CPU (with another seed when the request fixed one) and the
take's notes say so. Lyrics stay **Partial**.

## Structured Composition (ADR-0026, 2026-11-15)

Create's second engine. X-Sample writes the notes (`generation/composer.py`, rule-based, not a
neural model) and renders each instrument by itself with FluidSynth and GeneralUser GS, so a
take is a mix to listen to plus one genuine track per instrument, their MIDI files and
`score.json` with every note. Instruments: piano, violin, cello, flute, strings, guitar,
synth pad, bass, drums. Feels: ballad (R&B, soul, cinematic, orchestral), pop, jazz, ambient.
Instrumental only, 4/4 only.

The description is read by a keyword reader (`generation/brief.py`), which shows what it
understood and what it assumed; every field can be set explicitly. "Automatic" uses
Structured Composition unless the brief asks for vocals, a reference recording or an
instrument it does not have.

Verified on the reference machine:

| What | Result |
|---|---|
| GUI run of the owner's brief (Create, Structured Composition, piano/violin/bass/drums, 76 bpm, 180 s) | take after 14.6 s on CPU; 185.8 s, A minor, 57 bars; preview served; 4 tracks in the Editor; piano gain changed; closed, reopened identical with no issues; mix exported (24-bit WAV, 185.8 s). No console error, no request left 127.0.0.1. Log and screenshots: `%LOCALAPPDATA%\X-Sample\evaluations\2026-11-15-v030\create-walk\` |
| Exported mix, measured | sample peak -3.9 dBFS, true peak -3.9 dBTP, 0 clipped samples, no silence inside the piece, 0 click candidates, -21.2 LUFS integrated (unmastered), loudness range 11.3 LU |
| `pytest -m generation tests/test_composition_models.py` | the mix equals the sum of its parts; the project export equals the mix; muting the violin removes exactly the violin; the same seed renders the same audio; a cancelled run leaves no folder |
| Lengths | the score is written inside its duration for 10, 20, 30, 60, 120, 180, 300 and 600 s in all four feels (unit test). Rendered, accepted, closed, reopened identical and exported through a real engine (API, not GUI): 300 s asked (4 instruments) gave 304.9 s, 65 bars, composed in 22.2 s, tracks placed in 7.7 s, export 1.0 s; 600 s asked (7 instruments) gave 602.7 s, 189 bars, composed in 46.2 s, tracks placed in 29.8 s, export 2.0 s. Both exports: peak -3.0 dBFS, 0 clipped samples, no internal silence, 0 click candidates. Peak worker memory (RSS of the engine's children): 190 MiB while composing, 151 MiB while importing and exporting. `%LOCALAPPDATA%\X-Sample\evaluations\2026-11-15-v030\long-compositions\long_compositions.json` |

Not verified: how any of it sounds. The form and patterns are those of the piece the owner
approved, but the melodies of a new piece are written by rule and nobody has listened to one.
