# X-Sample

Local Windows music editor and production workspace. The development branch combines X-Sample’s multitrack editor with ECOA’s style catalog and access to its audio library. Optional engines run locally. See [architecture decisions](docs/DECISIONS.md) and [listening evaluations](docs/V030.md).

## Start an R&B piano project

1. Open **Create**. Choose **R&B piano · Backing** for an editable piano accompaniment at 90 BPM. Change tempo and key as needed. The preset uses song form, phrase dynamics and vocal focus. With Salamander installed it selects the sampled piano. Otherwise it uses the existing SoundFont renderer.
2. For a stereo draft choose **R&B piano · Song**. Write your lyrics or choose a rhyme pattern and use **Write lyrics from the brief** with the local lyric model installed. Review rhyme, wording and timing. A style describes a voice and does not load a singer checkpoint.
3. To mix the lead independently, use the backing workflow and add a separate lead. Arrange around the accepted vocal, audition the new take and compare with the original before accepting it. Listen for piano attacks covering consonants and fills crossing phrase boundaries.
4. In the Editor, enable **Master export** and choose a loudness target. Check the reported result. The peak ceiling and limiting budget can prevent reaching the target. Fix masking on individual tracks before mastering.

## Use a sample with a vocal

- Open a project with one source and saved lyrics. In Create, **Replace brief with project lyrics + sample · R&B · 80%** loads the full sample up to eight minutes. This replaces the browser brief. Edit genre and subgenre or remove the reference for a fresh generation. Choose Psalm 71 under the worship direction for new lyrics inspired by that passage.
- Analyze the sample first. A timing guide appears when there is enough level and beat evidence. Check the suggested vocal window by ear. A stereo take can ignore section cues. **Separate lead** uses the existing backing unchanged and can fade the isolated vocal inside the estimated window. Review any cut words before accepting a take.
- The Sample page transcribes saved recordings in English or Portuguese with the optional local Whisper runtime. Search ECOA notes from Assistant and append selected excerpts only after reading them. The import browser also reads playlist audio copies.

### Reviewing a song

Create keeps the brief, vocal choice and lyrics visible. Expand **Lyrics & voice settings**, **Instruments, tempo & key**, or **Engine & performance** for finer controls. **Check English rhymes** shows line endings, matching rhyme groups and estimated syllables with the optional local CMUdict installation. An unknown word can leave a count blank. No lyrics are uploaded.

For an instrumental opening and ending, compare the stereo take with a **Separate lead** on an analyzed backing. The stereo model can ignore timing instructions. Audition the separate lead for missing words before accepting it. See [ADR-0037](docs/DECISIONS.md) for the experimental local CPU adapter, installation details and limitations.

## Bring in samples

- Record your microphone or system output with the Recorder. Start capture explicitly, then stop and save or discard. Use recordings you have rights to use.
- From **Import audio → Browse ECOA library**, select a file and **Import a copy**. X-Sample reads media in `data/samples/*/sample.*`, `data/recordings` and `data/music/songs`. It leaves ECOA’s files and database untouched. Set `$env:ECOA_HOME = 'C:\dev\ecoa\ecoa'` before launching if you need to change the default home. Point it at the folder containing `data`.
- On Sample, choose **Use as reference** for a local audio generation request. A stereo reference does not provide independent instrument controls.

## What works today

- **Projects:** create, open, save, close and reopen; edits persist. Originals are stored read-only and never modified.
- **Import:** WAV, MP3, FLAC, OGG and M4A (also Opus/AAC/AIFF), resampled to the project rate, optional mono/stereo conversion.
- **Timeline:** waveforms, zoom, scroll, click to move the playhead, drag to select, keyboard control, multiple tracks (mute, solo, gain).
- **Editing (non-destructive):** trim to selection, slice into named samples, reset trim, remove clips.
- **Playback:** the engine renders previews (up to 120 s) and the browser plays them.
- **Export:** samples or selections as WAV (16/24-bit, float) or FLAC, downloadable.
- **Recording:** microphone or system audio (WASAPI loopback) with level meters, clipping warning, stop-and-save or discard. Recording happens only after you press Start and is saved into the open project; nothing leaves your computer.
- **System tab:** Phase 0 dashboard (backends, DirectML probes, smoke jobs).

## Requirements

- Windows 10/11, DirectX 12 GPU (reference: AMD Radeon RX 5700 XT)
- [uv](https://docs.astral.sh/uv/) (provides Python 3.12), Node.js 22+, FFmpeg and ffprobe on `PATH`

## Setup

```powershell
cd engine; uv sync; cd ..
cd ui; npm ci; npm run build; cd ..
```

## Run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

The engine listens on `http://127.0.0.1:8765` only and prints a launch URL containing a one-time token (`#token=…`). The browser opens it automatically; the token changes on every start. Projects are stored in `Documents\X-Sample Projects` (override with `--projects-dir` or `XSAMPLE_PROJECTS_DIR`).

Development (Vite hot reload + engine): `powershell -ExecutionPolicy Bypass -File scripts\dev.ps1`

## Test

```powershell
cd engine
uv run pytest            # unit, integration, API, security, worker isolation, long audio
uv run pytest -m gpu     # DirectML verification on the GPU
uv run pytest -m hardware  # opt-in: records from the real microphone and loopback (see below)
uv run ruff check . ; uv run ruff format --check . ; uv run mypy
cd ..\ui
npm run check            # typecheck, lint, format
npx playwright install chromium   # first time only
npm run test:e2e
```

`-m hardware` opens your default microphone for about 3 seconds and plays a short, quiet 440 Hz tone on your default output so the loopback has something to capture. Recorded audio is deleted afterwards; only measurements are written to `engine/test-reports/hardware_recording.json`.

No other test downloads models, contacts the network or touches audio devices.

## Limits

The catalog works without ECOA installed. Audio import requires its files. ECOA live transcription, playlist editing, chat history and automatic memory remain separate. Structured backing needs the local instrument runtime. Stereo generation and automatic lyrics need their respective ACE-Step components. Natural singing, rhyme accuracy and vocal separation require listening review. No studio-quality guarantee is implied.
