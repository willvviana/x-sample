# First Production-Ready Music Release

Owner's requirements (received 2026-11-15, appended to this milestone as given) and the
state of the work. The release package is outside the repository:
`%USERPROFILE%\Documents\X-Sample\releases\first-single\`. Generated audio, the score of the
composition, model weights and temporary inference files are never committed.

## State (2026-11-15)

**Update, 2026-11-15 (later): the owner listened to v1 and approved how it sounds ("sounds
professionally produced"). It is the production-quality reference for v0.3.0
(`docs/V030.md`) and stays unchanged. The approval is of the sound only: the rights items
below are still open and nothing has been published.** The text that follows is the state
before the review.

**AWAITING HUMAN LISTENING APPROVAL. Commercial publication blocked until the owner decides
on the flagged rights items.** Nothing has been published.

- Version v1 of an original 2:53 instrumental (D minor, 76 bpm; piano, violin, bass, drums)
  exists as a 24-bit 48 kHz WAV master, a 320 kbps MP3, a 32 s preview, four genuine
  instrument tracks, an editable X-Sample project and reports.
- It was written as a score and rendered locally, one instrument at a time, with FluidSynth
  and GeneralUser GS (`engine/tools/produce_release.py`). ACE-Step 1.5 produced one full
  stereo mix from the same brief for comparison only: it has no separate instruments and its
  commercial use rests on its authors' unverified statements.
- Measured on the exported files (`engine/src/xsample/audio/mastering.py`): −15.7 LUFS
  integrated (the −14 target would have needed more than 3 dB of limiting), true peak
  −1.1 dBTP (MP3 −1.0), no clipping, no silence inside the piece, no click candidates in the
  master, loudness range 10.9 LU.
- The project's export equals the sum of the four tracks sample for sample; muting a track
  changes the export exactly; the project reopens identically.
- Not verified: how it sounds (nobody has listened), originality against other music, the
  origin of every sample in the SoundFont (its author's own caveat), authorship status of a
  machine-written composition.
- Not built: pan and effects in the Editor (pan and reverb are set at render time), a
  compose route or UI (the producer is a command-line tool).

## Requirements

### 1. Prioritize the first finished composition

The primary deliverable is one complete, original, editable, commercially suitable
instrumental release candidate. Do not spend the majority of the sprint expanding unrelated
AI capabilities. Use the existing ACE-Step 1.5 and FluidSynth integrations first, provided
their actual output and rights meet the requirements. Improve the current pipeline rather
than replacing working components unnecessarily. The first composition takes priority over
additional vocal models, conversational improvements, or new UI features; continue those
after the instrumental release candidate is produced, or in parallel only when doing so
does not delay it.

### 2. Musical composition and arrangement

A 2-3 minute emotional R&B/cinematic instrumental. Tempo about 76 BPM. Piano: primary
harmonic and melodic foundation. Violin: expressive counter-melody and emotional
development. Bass: warm, supportive low-frequency arrangement. Drums: subtle R&B groove.
Vocals: none. Deliberate structure: introduction, main theme, development, emotional peak,
resolution, natural ending; section durations may vary according to musical coherence.
Avoid repetitive looping, abrupt section changes, mismatched keys, timing drift and
unnatural endings. Verify tempo, harmony and continuity between sections. If a generated
section is weak, regenerate or replace that section rather than restarting the entire
composition.

### 3. Independent instrument editing

Prefer genuine independently generated or rendered instrument tracks (piano, violin, bass,
drums). They must support individual volume, pan, timing, mute, solo, effects and export
where implemented. Do not label a full stereo generation as independently editable
instrument stems. If ACE-Step generates a stereo arrangement, preserve it as a stereo track
and use separately rendered instrument parts where appropriate. Do not use restricted
research-only source separation to create commercial editing stems.

### 4. Audio production and mastering

Implement or reuse real audio processing. Analyze: integrated LUFS, short-term loudness,
sample peak, true peak, clipping, silence, stereo balance, low-frequency balance, dynamic
range, transition discontinuities. Provisional targets: integrated loudness about −14 LUFS,
adjusted for musical dynamics; maximum true peak no higher than −1 dBTP; no unintended
digital clipping; no unintended silence; no audible clicks at clip boundaries; no excessive
compression; natural musical dynamics. Do not force a numeric target if doing so noticeably
damages the sound. Export: lossless WAV master (preferably 24-bit PCM at 44.1 or 48 kHz), a
high-quality compressed listening/distribution copy, individual instrument tracks where
genuinely available. Measure the actual exported files, not just the internal project mix.

### 5. Originality and commercial licensing

Create original music from original prompts and musical arrangements. Do not imitate a
named artist, copyrighted recording or existing composition. Do not use copyrighted
reference audio without appropriate permission. Document: model versions, model checkpoint
licenses, source-code licenses, SoundFont and sample licenses, training-data rights
statements, known licensing uncertainties, generation prompts, musical arrangement
decisions, asset provenance. Do not interpret an MIT software license as automatic proof
that every model output is commercially cleared. Use available similarity checks to flag
obvious repetition or resemblance, but do not claim that automated checks guarantee
originality or freedom from copyright claims. If any material licensing issue remains
unresolved, mark the release as blocked for commercial publication.

### 6. Real listening review

Automated signal analysis is necessary but insufficient. Generate a complete review
package: full composition, short preview, individual tracks where available, technical
audio report, production notes, known quality limitations, project file and reopening
instructions. Do not claim the composition is professional-quality or release-ready based
only on model inference, signal measurements or classifier results. Mark the release
candidate as AWAITING HUMAN LISTENING APPROVAL. The owner listens and gives feedback; then
the specific sections or instruments that need improvement are revised. Do not publish
without the owner's explicit approval.

### 7. Delivery location

Store the release package outside the Git repository in a dedicated local release directory
(`releases/first-single/` with `master/`, `previews/`, `stems/`, `project/`, `reports/`,
`metadata/`). Do not commit generated audio, model weights, datasets or temporary inference
files. Preserve the editable X-Sample project.

### 8. Deadline and execution priority

Within the existing 72-hour sprint, in this order: (1) a coherent 30-second proof of
concept; (2) the complete 2-3 minute arrangement; (3) independently editable tracks wherever
technically possible; (4) mix, master and export; (5) project persistence, technical quality
and licensing; (6) the listening review package; (7) vocals, lyrics, genre transformation,
stem separation and conversational assistant improvements with the remaining time. Do not
sacrifice the finished instrumental to pursue every feature simultaneously.

### 9. Acceptance criteria

1. A complete 2-3 minute composition exists.
2. The music was genuinely generated or synthesized locally.
3. The intended instruments are present and musically coherent.
4. The composition has a meaningful beginning, development and ending.
5. Independent instrument editing works wherever separate tracks exist.
6. The project saves and reopens correctly.
7. The final WAV matches the accepted arrangement.
8. Technical audio checks pass.
9. Commercial licensing evidence has been documented and any unresolved rights are flagged.
10. The complete listening package is available locally.

Completion of automated production does not constitute approval for publication. The
release remains pending until the owner listens to and approves it.

### 10. Token-efficient execution

Reuse verified models and the existing implementation; avoid repeated architecture
discussions and unnecessary downloads; targeted tests during development and full
regression gates before verified commits; concise reports; progress kept in the project
documentation; continue autonomously within the authorized scope; commit and push verified,
non-destructive code changes to `dev/v0.2.0`; do not modify `main` or release tags; do not
publish music without approval.

## Acceptance criteria against v1

| # | Criterion | State |
|---|---|---|
| 1 | Complete 2-3 minute composition | Met: 2:53 |
| 2 | Generated or synthesized locally | Met: score rendered with FluidSynth on this PC |
| 3 | Intended instruments present and coherent | Present (tagger and analysis agree); coherence is for the listener to judge |
| 4 | Beginning, development, ending | Written that way; for the listener to judge |
| 5 | Independent instrument editing | Met for gain, mute, solo, timing, split, export; pan and effects are not in the Editor |
| 6 | Project saves and reopens | Met: identical structure and identical export |
| 7 | Final WAV matches the arrangement | Met: export equals the sum of the tracks; master differs by gain and limiting only |
| 8 | Technical audio checks | Met except loudness: −15.7 LUFS instead of about −14, on purpose |
| 9 | Licensing documented, unresolved rights flagged | Met: documented; two items flagged, publication blocked on them |
| 10 | Listening package available locally | Met |
