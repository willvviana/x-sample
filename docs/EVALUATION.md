# Analysis evaluation (v0.2.0)

How the musical analysis is measured, on what data, and the current results. Synthetic and
real-audio results are reported **separately**: the synthetic numbers show that the analyzers
work as designed on clean material; only the real-audio numbers say how they behave on music.

## Evaluation data

All datasets live outside the repository in `%LOCALAPPDATA%\X-Sample\eval-datasets` and are
never shipped with the application. Each folder has a `MANIFEST.json` with the source URL, DOI,
license, attribution and the SHA-256 of every kept file. Only small subsets were fetched.

| Dataset | Source / license | Fetched | Annotations used |
|---|---|---|---|
| GuitarSet 1.1.0 | Zenodo 10.5281/zenodo.3371780, CC BY 4.0 (Xi et al., ISMIR 2018) | `annotation.zip` in full (39.1 MB, MD5 verified); 48 mono-mic takes (players 00 and 03, Funk and Jazz, comp and solo) pulled from `audio_mono-mic.zip` by HTTP range requests (77.7 MB, per-member CRC-32 verified) | beats/downbeats, tempo, key, performed chords, notes |
| BabySlakh (16 kHz) | Zenodo 10.5281/zenodo.4603870, CC BY 4.0 (Manilow et al., WASPAA 2019) | Complete archive streamed (882,818,115 bytes, MD5 from Zenodo verified): all 20 tracks; mix, `all_src.mid`, per-stem MIDI and metadata kept (152 MB), audio stems dropped | tempo map and meter from MIDI; instruments from stem programs and MIDI notes (tagging) |
| MusicNet 1.0 | Zenodo 10.5281/zenodo.5120004, CC BY 4.0 (Thickstun et al., ICLR 2017) | First 400 MB of the 11.1 GB archive streamed and stopped; kept 10 recordings of the solo piano / violin ensembles with their labels: 8 solo piano, 1 solo violin, 1 violin + piano | note labels (beat positions, violin notes); movement key for 7 recordings |
| Schubert Winterreise 2.1 | Zenodo 10.5281/zenodo.10839767; dataset and annotations CC BY 3.0 (Weiß et al., ACM JOCCH 2020); HU33 audio Public Domain Mark (`license_HU33.txt`) | Fetched 2026-10-29 with approval by HTTP range requests from the 517 MB zip (CRC-32 verified, 175 MB kept): README, license files, global keys, and for the **HU33** performance only (Hüsch/Müller 1933, mono 22.05 kHz) the 24 songs' audio, chords, measures, local keys (annotator 1) and score-aligned notes. **SC06 not fetched**: the README calls it CC BY 3.0 but `license_SC06.txt` points to CC BY-NC-ND 3.0 (non-commercial) | global key, chords, measures (downbeats), voice/piano notes (singing and piano truth) |
| Medley-solos-DB 1.2 | Zenodo 10.5281/zenodo.3464194, CC BY 4.0 | **Not fetched.** One 7.9 GB `.tar.gz`; the piano, tenor sax and violin test clips start 2.2–3.4 GB into the stream, so no small selective download exists. Needs approval. | — |
| MAESTRO, FMA medium | — | Not fetched (by decision) | — |

Notes:
- MusicNet keys come from the movement (e.g. Op. 14/2 i in G major), not only the work title;
  movements whose key differs from the title or is ambiguous are not key-scored.
- MusicNet labels have a reported ~4 % error rate; GuitarSet chords are the performed (not the
  lead-sheet) annotation. Since 2026-10-29 they are reduced like mir_eval's `majmin`: the
  chord's tones within the octave after extensions and omissions must form exactly a major or
  minor triad (`B:7(#9)` → B major, `D:(5,2,b7,4)` → excluded); 9ths, 11ths and 13ths are
  ignored; dim, hdim, aug, sus, power chords and chords without a third or fifth are excluded.
  Before that, interval-only chords without a third were mapped to major (an evaluator bug).
- The melody tracker only searches from C3 upwards; reference notes below C3 are excluded.

Reproduce:

```powershell
cd engine
uv run python tools/bench_synthetic.py      # -> test-reports/synthetic_bench.json
uv run python tools/eval_real_audio.py      # -> test-reports/real_audio_eval.json (needs the local datasets)
uv run python tools/eval_real_audio.py --beat-model --backend directml   # + Beat This! fields
uv run python tools/eval_tagger.py --backend directml   # -> test-reports/tagger_eval.json
```

Metrics: tempo Acc1 (±4 %) and Acc2 (also ×2, ×½, ×3, ×⅓); beat/downbeat F-measure (±70 ms,
first 5 s skipped); MIREX key score (1 / 0.5 fifth / 0.3 relative / 0.2 parallel); chord
overlap at 50 ms steps (maj/min classes, and the full five qualities); melody note accuracy
(reference notes whose middle falls on an estimated note within ±0.5 semitone).

## Results — DSP analyzers (CPU), 2026-10-29 (analyzer `dsp-0.2.0`)

The tables in this section are the first measurement, kept for reference; the current
numbers are in "Accuracy investigation" at the end.

### Synthetic (13 generated pieces with exact ground truth)

Pop, minor, noisy, slow, fast, tempo drift, 3/4, drumless piano, R&B with sevenths and
inversions, R&B with sax lead, R&B with violin lead and sections, violin ballad, noisy sax.

| Acc1 | Acc2 | Beat F | Downbeat F | Key (MIREX) | Chord maj/min | Chord full | Lead melody |
|---|---|---|---|---|---|---|---|
| 0.77 | 1.00 | 0.92 | 0.92 | 0.91 | 0.82 | 0.66 | 0.81 |

Failures: the 72, 174 and 3/4-at-150 BPM pieces are detected at the octave (Acc2 only), which
also breaks their beat F (~0.65) and the waltz's chords and key; sevenths under a lead line; the
drumless violin ballad's melody (0.25).

### Real audio (licensed subsets above)

| Subset | n | Acc1 | Acc2 | Beat F | Downbeat F | Key | Chord maj/min | Chord full | Melody |
|---|---|---|---|---|---|---|---|---|---|
| GuitarSet Funk comp | 12 | 0.50 | 0.50 | 0.62 | 0.45 | 0.72 | 0.49 | 0.26 | — |
| GuitarSet Funk solo | 12 | 1.00 | 1.00 | 0.57 | 0.29 | 0.43 | — | — | 0.51 |
| GuitarSet Jazz comp | 12 | 0.42 | 0.83 | 0.46 | 0.30 | 0.48 | 0.30 | 0.19 | — |
| GuitarSet Jazz solo | 12 | 0.58 | 0.92 | 0.51 | 0.23 | 0.32 | — | — | 0.57 |
| MusicNet solo piano | 8 | 0.13 | 0.50 | 0.48 | — | 0.88 (6 scored) | — | — | — |
| MusicNet solo violin | 1 | 0.00 | 1.00 | 0.45 | — | 0.30 | — | — | 0.39 (violin) |
| MusicNet violin + piano | 1 | 0.00 | 0.00 | 0.54 | — | — | — | — | 0.20 (violin) |
| BabySlakh (MIDI-rendered band) | 2 | 0.50 | 0.50 | 0.56 | 0.38 | — | — | — | — |

**Against the v0.2.0 acceptance targets** (tempo Acc2 ≥ 95 %, beat F ≥ 0.85, key ≥ 80 %, chord
maj/min ≥ 70 %), the DSP analyzers pass on synthetic material but **fail on real audio** except
for key on classical piano. v0.2.0 is therefore not complete.

Diagnosed causes (not tuned away, to avoid fitting this small subset):
- Funk comping: tempo locks to a 4:3-related rate (114→150, 97→130, 108→143 BPM); dense
  16th-note strumming makes a dotted-beat period look strong.
- Solo guitar: tempo right but beats on the off-beat (one Funk solo: F 0.0, 0.96 when shifted
  by half a beat); the phase check relies on kick/bass energy that solo instruments lack.
- Classical: expressive tempo; beat tracking assumes a slowly varying tempo.
- Chords: real voicings (9ths, 13ths, altered dominants, rootless jazz voicings) and guitar
  string resonance differ from triad/seventh templates.
- Melody: guitar and violin solos have fast passages, double stops and notes below C3.

Instrument and genre recognition, and vocal activity, are **not evaluated**: they need models
that have not been approved. The UI reports them as unavailable.

### Resources

10-minute R&B fixture through the real worker (CPU): 12.7 s analysis, 216 MiB peak worker
memory (+24 MiB vs a 60 s file), 712 KiB sidecar. 30–45 s pieces analyse in 0.3–0.9 s.

## Results — Beat This! small0 beats and downbeats (ADR-0012), 2026-10-29

`uv run python tools/eval_real_audio.py --beat-model --backend directml` scores the installed,
pinned ONNX exports through the engine's `BeatTracker`, next to the DSP tracker on the same
files. Model tempo is 60 / median beat interval. Re-run with the complete BabySlakh set: 50
items ran on DirectML; the 28 shorter than 30 s ran the dynamic-length export on CPU. A
CPU-only run gave identical scores on every item (earlier run, 60 items).

**Training-data overlap.** Beat This! was trained on 16 datasets including **GuitarSet**
(CPJKU/beat_this_annotations), so its GuitarSet scores are *not* a held-out measurement and
must not be read as expected real-world accuracy. MusicNet and Slakh/BabySlakh are not in its
training data and are the held-out results. Nothing was tuned on any of these subsets.

`F any level` is a secondary metric: the best beat F against the reference at ×½, ×1 and ×2
metrical level, because MusicNet's reference beats follow the notated beat (e.g. eighths at
225 BPM, halves at 44 BPM). The primary metric is plain beat F.

| Subset | Held out? | n | Beat F (DSP → model) | F any level | Downbeat F | Acc1 | Acc2 |
|---|---|---|---|---|---|---|---|
| MusicNet solo piano | yes | 8 | 0.48 → 0.62 | 0.53 → 0.63 | — | 0.13 → 0.38 | 0.50 → 0.38 |
| MusicNet solo violin | yes | 1 | 0.45 → 0.43 | 0.45 → 0.56 | — | 0.00 → 0.00 | 1.00 → 1.00 |
| MusicNet violin + piano | yes | 1 | 0.54 → 0.82 | 0.55 → 0.82 | — | 0.00 → 1.00 | 0.00 → 1.00 |
| **MusicNet (all)** | yes | 10 | **0.48 → 0.62** | 0.52 → 0.64 | — | 0.10 → 0.40 | 0.50 → 0.50 |
| **BabySlakh** | yes | 20 | **0.70 → 0.80** | 0.79 → 0.82 | 0.51 → 0.63 | 0.70 → 0.75 | 0.90 → 0.80 |
| **Held out, pooled** | yes | 30 | **0.63 → 0.74** | — | — | 0.50 → 0.63 | 0.77 → 0.70 |
| GuitarSet Funk comp | **no (trained on)** | 12 | 0.62 → 0.94 | 0.70 → 0.94 | 0.45 → 0.90 | 0.50 → 1.00 | 0.50 → 1.00 |
| GuitarSet Funk solo | **no** | 12 | 0.57 → 0.62 | 0.72 → 0.70 | 0.29 → 0.33 | 1.00 → 1.00 | 1.00 → 1.00 |
| GuitarSet Jazz comp | **no** | 12 | 0.46 → 0.81 | 0.65 → 0.90 | 0.30 → 0.72 | 0.42 → 0.67 | 0.83 → 1.00 |
| GuitarSet Jazz solo | **no** | 12 | 0.51 → 0.70 | 0.74 → 0.81 | 0.23 → 0.45 | 0.58 → 0.50 | 0.92 → 1.00 |
| GuitarSet (all) | **no** | 48 | 0.54 → 0.77 | 0.70 → 0.84 | 0.32 → 0.60 | 0.63 → 0.79 | 0.81 → 1.00 |

Per-item notes (held out): the model fixes the accompanied-violin tempo (100.9 → 187.5 BPM vs
191.4) and most piano tempi, but chooses a different metrical level on some piano movements
(2390: 166.7 vs 224.7; 2392: 93.7 vs 43.8) and the solo violin (93.7 vs 187.9). On BabySlakh
the model scores F ≥ 0.82 on 15 of 20 tracks; failures: Track00009 (76.9 vs 120 BPM, F 0.21),
Track00020 (176.5 vs 120, F 0.31), Track00013 (correct tempo, F 0.26) and Track00012 (correct
tempo, F 0.00 for every tracker, which suggests an offset between the MIDI reference and the
render rather than a tracking error; it is kept, not removed). Track00018 is at half tempo
(69.8 vs 137.0). The model's Acc2 on BabySlakh (0.80) is below DSP's (0.90): Track00009 and
Track00020 are 2:3-type errors that DSP avoids.

**Against the v0.2.0 targets** (Acc2 ≥ 95 %, beat F ≥ 0.85): still not met on held-out real
audio. The remaining gaps are metrical-level choice (no tempo continuity or prior in the
minimal postprocessor) and expressive classical timing. The held-out sample (30 items: 10
MusicNet, 20 synthesised BabySlakh renders) is still small, so these figures have wide
uncertainty.

### Tempo-continuous decoding (DBN) — evaluated, not adopted

`analysis/beat_dbn.py` is a NumPy bar-pointer HMM with Viterbi decoding (Krebs et al. 2015,
Böck et al. 2016; no madmom code), run on the same model logits with beat_this's DBN
defaults (55–215 BPM, 3 or 4 beats per bar, transition λ 100, observation λ 16, peak
correction). No parameter was changed after seeing results.

| Subset | Held out? | Beat F minimal → DBN | Acc1 | Acc2 | Downbeat F |
|---|---|---|---|---|---|
| MusicNet (10) | yes | **0.62 → 0.54** | 0.40 → 0.20 | 0.50 → 0.50 | — |
| BabySlakh (20) | yes | 0.80 → 0.80 | 0.75 → 0.80 | 0.80 → 0.85 | 0.63 → 0.62 |
| Held out, pooled (30) | yes | **0.74 → 0.71** | 0.63 → 0.60 | 0.70 → 0.73 | — |
| GuitarSet (48) | no | 0.77 → 0.77 | 0.79 → 0.73 | 1.00 → 0.96 | 0.60 → 0.57 |

With the complete BabySlakh set the DBN is equal on BabySlakh and worse on MusicNet, so it
is still worse on held-out audio overall (pooled beat F 0.74 → 0.71). On MusicNet this is mainly because the 215 BPM ceiling forces fast
references (MusicNet 2628 at 191 BPM, 2633 at 215 BPM) to half tempo, which the minimal
postprocessor got right. Widening the range to fit these items would be tuning to the
evaluation set, so the minimal postprocessor stays the default; the DBN remains available
to `tools/eval_real_audio.py` (fields `dbn_*`) for future, larger held-out sets. It decodes
10 minutes in about 3 s on the reference CPU.

Remaining held-out tempo errors are mostly 2:3 and 3:4 relations (MusicNet 2390: 166.7 vs
224.7; 2556: 150 vs 224.7), consistent with compound meters whose reference counts eighth
notes, and one 3:2 error on a pop/rock render (BabySlakh Track00020). Better held-out data is
needed before the metrical level can be improved without fitting this subset
(`docs/MODELS.md`).

### Model resources (reference machine)

| | CPU (Ryzen 7 3700X) | DirectML (RX 5700 XT) |
|---|---|---|
| One 30 s chunk | 720 ms | 115 ms |
| Beat model, 10 min of audio (in the worker) | 15.1 s | 4.1 s |
| Whole analysis, 10 min | 26.7 s | ~16 s |
| Real-audio eval, 73 min total | 111 s | 31–33 s |
| Peak dedicated VRAM | — | ~570 MiB |
| Worker peak memory, 10 min (60 s → 600 s) | 1025 → 1058 MiB | 1661 → 1690 MiB |
| Max logit difference vs torch / vs CPU | 1e-4 | 1e-4 |

The DirectML figure includes one extra CPU run of the first chunk for the parity check.

## Results — PANNs MobileNetV1 instrument, vocal and genre tagging (ADR-0013), 2026-10-29

`uv run python tools/eval_tagger.py --backend directml` runs the installed, pinned export
through the engine's `Tagger` (same NumPy front end, 10 s windows with a 5 s hop, label
mapping and thresholds as the analysis job) on all 78 local items; every item ran on
DirectML. The thresholds (detected ≥ 0.5, uncertain ≥ 0.2), the AudioSet → X-Sample label
mapping and the two decision rules below were fixed before the run and were not changed
afterwards. None of these datasets is part of AudioSet (the model's training data); whether a
MusicNet or GuitarSet recording also appears in some YouTube upload cannot be ruled out.

Ground truth (details in the tool's docstring): BabySlakh instruments from the stems' General
MIDI programs (a stem counts when its MIDI file has notes; programs that only partly match a
label, e.g. synth strings for Strings, are skipped for that label); MusicNet instruments from
its note labels and genre Classical; GuitarSet: guitar only, style code as genre (this subset
holds Funk and Jazz only). **No item contains singing, rapping or speech**, so vocal labels are
scored on negatives only; **no item is labelled R&B, Soul, Pop, Hip hop or any other genre
than Classical, Funk and Jazz**.

Decision rules (fixed beforehand): a label is *evaluated* when ≥ 5 labelled pieces have it and
≥ 5 do not (pooled); a genre may be reported as *detected* only with ≥ 10 pieces each way,
precision ≥ 0.8 and recall ≥ 0.5 at the detect threshold. Result: evaluated = Piano, Organ,
Synthesizer, Guitar, Bass, Drums, Strings, Flute, Classical, Funk, Jazz; **no genre meets the
evidence rule, so every genre is shown as uncertain at most.**

Piece level (a label is predicted when its highest window score reaches the threshold).
P = precision, R = recall, FPR = false-positive rate, AUC = threshold-free ranking quality;
"—" = undefined (no predictions or no positives).

| Label | Data (pos/neg pieces) | @0.5 P / R | @0.2 P / R | FPR @0.5 | AUC |
|---|---|---|---|---|---|
| **Piano** | MusicNet (9/1) | 1.00 / 0.89 | 1.00 / 1.00 | 0.00 | 1.00 |
| Piano | BabySlakh (19/0) | 1.00 / 0.05 | 1.00 / 0.79 | — | — |
| Piano | pooled (28/49) | 1.00 / 0.32 | 1.00 / 0.86 | 0.00 | 1.00* |
| **Violin** | MusicNet (2/8) | 1.00 / 1.00 | 0.67 / 1.00 | 0.00 | 1.00 |
| Violin | pooled (2/62) — *not evaluated (< 5 positives)* | 1.00 / 1.00 | 0.67 / 1.00 | 0.00 | 1.00 |
| **Saxophone** | BabySlakh (4/16) — *not evaluated* | — / 0.00 | 0.50 / 0.25 | 0.00 | 0.78 |
| Strings | MusicNet (2/8) | 1.00 / 1.00 | 0.67 / 1.00 | 0.00 | 1.00 |
| Strings | BabySlakh (8/6) | — / 0.00 | — / 0.00 | 0.00 | 0.48 |
| Guitar | GuitarSet (48/0) | 1.00 / 1.00 | 1.00 / 1.00 | — | — |
| Guitar | BabySlakh (20/0) | 1.00 / 0.15 | 1.00 / 0.60 | — | — |
| Guitar | pooled (68/10) | 1.00 / 0.75 | 0.98 / 0.88 | 0.00 | 0.95* |
| Drums | BabySlakh (20/0); pooled (20/58) | 1.00 / 0.05 | 1.00 / 0.20 | 0.00 | 0.97* |
| Bass | BabySlakh (19/1); pooled (19/59) | — / 0.00 | — / 0.00 | 0.00 | 0.37 |
| Organ | BabySlakh (5/15) | 0.00 / 0.00 | 0.42 / 1.00 | 0.27 | 0.69 |
| Synthesizer | BabySlakh (9/4) | — / 0.00 | 0.50 / 0.11 | 0.00 | 0.69 |
| Brass | BabySlakh (4/16) — *not evaluated* | 1.00 / 0.50 | 1.00 / 0.75 | 0.00 | 0.80 |
| Flute | BabySlakh (6/14) | — / 0.00 | 0.67 / 0.33 | 0.00 | 0.85 |
| Cello, Clarinet | no positives (0/64, 0/78) | — | — | 0.00 | — |
| **Singing** | no positives (0/66 pieces, 0/1149 windows) | — | — | **0.00** | — |
| Rapping / Speech | no positives (0/78) | — | — | 0.00 / 0.013 | — |
| **R&B**, Soul, Pop, Hip hop, … | no positives (0/10, MusicNet only) | — | — | 0.00 | — |
| Classical | MusicNet (10/0); pooled (10/48) | — / 0.00 | — / 0.00 | 0.00 | 1.00* |
| Funk | GuitarSet (24/24) | — / 0.00 | — / 0.00 | 0.00 | 0.79 |
| Jazz | GuitarSet (24/24) | — / 0.00 | — / 0.00 | 0.00 | 0.37 |

\* Pooled AUC compares positives and negatives from *different datasets* (e.g. Piano
negatives are almost all GuitarSet), so it partly measures dataset separation; the
per-dataset rows are the fairer reading. Window-level figures (10 s windows, BabySlakh and
MusicNet note onsets) are in `test-reports/tagger_eval.json`; they follow the same pattern
(e.g. Piano window recall 0.27 at 0.5, Violin 0.55, no false positives for any label at 0.5
except Organ 0.6 %).

What this supports and what it does not:
- **Piano and violin on real acoustic recordings** are detected reliably at the conservative
  threshold, with no false positives in this set — but on 9 and 2 positive recordings only.
- **Synthesised BabySlakh renders score low** for most instruments (piano recall 0.05 at 0.5,
  0.79 at 0.2; drums 0.05 / 0.20; bass never). BabySlakh is 16 kHz audio (no content above
  8 kHz, the model sees up to 14 kHz) rendered from MIDI with sample libraries, which is far
  from AudioSet's YouTube audio; this is a domain gap, not necessarily the expected accuracy
  on produced music, but it is the only multi-instrument labelled data we have.
- **Saxophone: not validated** (4 synthetic positives, recall 0 at 0.5).
- **Singing / vocal activity: not validated.** Only the false-positive rate on instrumental
  material is measured (0 of 66 pieces, 0 of 1149 windows). Recall needs licensed recordings
  with singing.
- **Genres: not validated.** R&B and every genre except Classical/Funk/Jazz have no labelled
  data; Classical scores stay below 0.2 on all MusicNet recordings (perfect ranking, no
  detections); Funk/Jazz on solo guitar are never shown. Genre output is therefore labelled
  uncertain and the user is expected to correct it.
- The 0.5 operating point favours precision; recall is low outside piano, violin and guitar.
  The thresholds were not tuned to these results (that would be fitting the evaluation set).

### Tagger resources (reference machine)

| | CPU (Ryzen 7 3700X) | DirectML (RX 5700 XT) |
|---|---|---|
| One 10 s window | ~6–10 ms | ~1.4–2.3 ms |
| Tagger inference, 10 min (120 windows) | 1.0 s | 0.38 s |
| Tagging step in the analysis job, 10 min (32 kHz decode + log-mel + inference) | 2.1 s | 1.6 s |
| Peak dedicated VRAM | — | ~48 MiB |
| Process RSS (tagger alone, 10 min) | 147 MiB | 194 MiB |
| Analysis worker peak with beat model + tagger, 10 min (60 s → 600 s) | 1024 → 1056 MiB | 1638 → 1668 MiB |
| Max difference vs complete torch model / DirectML vs CPU | ≤ 1e-3 (pure tones), ≤ 1e-6 (real audio) | 3e-7 |

Front-end parity: the NumPy log-mel matches torchlibrosa within 3e-4 dB on bins above −40 dB
(≤ 0.03 dB on near-silent bins of pure tones, a float32 STFT effect); the mel matrix equals
the checkpoint's within 1e-9. The tagging step is dominated by the second (32 kHz) decode, so
DirectML saves little; it is used only after the same strict, profiled parity check as the
beat model.

## Accuracy investigation, 2026-10-29 (analyzer `dsp-0.2.1`)

Goal: find out why key, chords, beats and tempo miss the v0.2.0 targets on real audio before
assuming a larger model is needed. Nothing was downloaded; no threshold or acceptance target
was changed.

### Root causes found

1. **Evaluation misalignment (evaluator).** With `--beat-model`, `eval_real_audio.py` scored
   key and chords on harmony computed from the DSP beat grid, while the analysis job uses the
   model's grid when the model is installed (`run.py`). Fixed: key/chord fields now come from
   the production path; the DSP-grid result is kept as `dspgrid_key_mirex` and
   `dspgrid_chord_majmin` for comparison.
2. **Chord-label reduction (evaluator).** GuitarSet's performed chords are full jazz voicings
   (`B:7(#9)/1`, `D:(5,2,b7,4)/4`, `G:9(13,*1,*5)/b7`). The old mapping read only the shorthand
   and mapped interval-only chords without a third to major. Now a mir_eval-like `majmin`
   reduction (see "Notes" above). This changes the measured chord score without any analyzer
   change, so it is a **scoring correction, not an improvement**.
3. **Chord decoder too sticky (analyzer).** In the chord HMM, one change cost 5.8 nats
   (self-transition 0.85, 60 chord states), i.e. a summed cosine margin of ~0.49 at emission
   scale 12. On real voicings the median per-beat margin between the best and second-best
   template is ~0.03–0.06, so the decoder held one chord through whole progressions (Gmaj7
   throughout the B blues `00_Jazz1-200-B_comp`; Em throughout `03_Jazz1-130-D_comp`). Key
   estimation inherits this because chord roots feed its tonic bonus.
4. **Fixed instrument/microphone resonances in GuitarSet's mono-mic audio (data).** The
   long-term spectrum of every comp take shows peaks near 196 Hz and 210 Hz **in every key**
   (Ab, A, B, D, Eb takes alike) — body resonances or open-string sympathetic ringing, not
   played notes. They add G and Ab to both treble and bass chroma, which explains the
   recurring G major / E minor estimates (Pachelbel progression in Eb → G minor for both
   players; B blues → G major). This is specific to the recording; correcting it in the
   analyzer would be fitting this dataset, so it is not corrected. GuitarSet's pickup-mix
   audio would separate the effect (needs approval, `docs/MODELS.md`).
5. **Annotation conventions (data).** GuitarSet keys are the lead-sheet key; solo takes are
   single-line improvisations, so their key score measures something the audio barely
   implies. MusicNet beat references follow the notated beat (eighths in compound meters),
   which turns plausible tracking into 2:3 "errors" that Acc2 does not cover. BabySlakh
   Track00012 scores F 0 for every tracker at the correct tempo (a MIDI-to-render offset is
   likely) and Track00011's reference tempo map reads 250 BPM. No item was removed.
6. **Tuning (ruled out as a main cause).** Estimated deviations from A440: GuitarSet +4 to
   +11 cents, MusicNet −3 to +26 cents (the solo violin), BabySlakh ~1 cent — inside the
   chroma's ±35-cent window.
7. **Beats and tempo.** Remaining held-out errors are metrical-level choices (2:3, 3:4, ×2) and
   expressive classical timing (Beat This! section above). Nothing safe to change without
   new held-out data or a larger model; the minimal postprocessor stays the default.

### Change made to the analyzer

`harmony.CHORD_EMISSION_SCALE` 12 → 30 (the self-transition stays 0.85); `ANALYZER_VERSION`
`dsp-0.2.0` → `dsp-0.2.1`, which invalidates cached sidecars. User corrections are untouched
(they live in the manifest). To avoid fitting the evaluation data, a sweep of scale
{6, 12, 20, 30, 45} × self-transition {0.5, 0.7, 0.85, 0.95} was judged only on the
**synthetic benchmark and GuitarSet player 00**; player 03 was held out. Results are flat from
20 to 45 on the development data; 30 is in the middle of that plateau.

| Chord maj/min (DSP grid, decoder only) | Synthetic (13) | GuitarSet p00 comps (dev, 12) | GuitarSet p03 comps (held out, 10) |
|---|---|---|---|
| scale 12 (before) | 0.82 | 0.58 | 0.42 |
| scale 30 (after) | 0.86 | 0.69 | 0.46 |

A regression test (`test_chord_decoder_follows_dense_voicings`) builds a two-beat progression
of 9th/13th voicings over a leaky chroma floor; it fails at the old scale (0.56) and passes at
30 (0.81).

### Before / after on real audio (production path: Beat This! grid on DirectML)

"Before" = the committed evaluator and analyzer; "aligned" = evaluator fixes 1–2 only;
"after" = aligned + analyzer change 3. Same files, same metrics. Beat This! was trained on
GuitarSet, but key and chords are computed by the DSP analyzers, which were not fitted to it
except as described above (player 00).

| Subset | n | Key: before → aligned → after | Chord maj/min: before → aligned → after | Chord full: before → after |
|---|---|---|---|---|
| GuitarSet Funk comp | 12 | 0.72 → 0.76 → 0.76 | 0.49 → 0.57 → **0.62** | 0.26 → 0.34 |
| GuitarSet Jazz comp | 12 | 0.48 → 0.48 → 0.58 | 0.30 → 0.41 → **0.54** | 0.19 → 0.33 |
| GuitarSet Funk solo | 12 | 0.43 → 0.39 → 0.52 | — | — |
| GuitarSet Jazz solo | 12 | 0.32 → 0.29 → 0.38 | — | — |
| GuitarSet player 00 (dev) | 24 | 0.56 → 0.57 → 0.71 | 0.52 → 0.57 → 0.70 | — |
| **GuitarSet player 03 (held out)** | 24 | **0.42 → 0.40 → 0.40** | **0.28 → 0.39 → 0.43** (10 scored) | — |
| GuitarSet (all) | 48 | 0.49 → 0.48 → **0.56** | 0.40 → 0.49 → **0.58** | 0.22 → 0.33 |
| MusicNet (key-scored) | 7 | 0.80 → 0.90 → 0.80 | — | — |

Two comp takes of player 03 have no performed chord that reduces to maj/min after fix 2 and
are no longer chord-scored (12 → 10). Synthetic benchmark after the change: Acc1 0.77,
Acc2 1.00, beat F 0.92, downbeat F 0.92, key 0.89 (was 0.91: the 3/4 piece, already at the
wrong metrical level, moves from Bb major to D minor), chord maj/min 0.86 (0.82), chord full
0.72 (0.66), melody 0.81. Beats and tempo are unchanged by design.

Regressions: MusicNet 1759 (Schubert D.958 iii, C minor) is estimated as its relative major
again (it was right only with the aligned grid and the old decoder; the relative-key choice
there is fragile), and per-item chord scores drop on 5 of 22 comps (largest:
`03_Jazz3-137-Eb_comp` 1.00 → 0.49). The held-out key score does not improve.

### Status against the v0.2.0 targets

| Target | Result (held-out or fairest reading) | Met? |
|---|---|---|
| Tempo Acc2 ≥ 95 % | 0.70 pooled held out (MusicNet 0.50, BabySlakh 0.80) | no |
| Beat F ≥ 0.85 | 0.74 pooled held out | no |
| Key ≥ 80 % | MusicNet 0.80 (7 movements); GuitarSet 0.56 (player 03 held out: 0.40) | only on classical piano, small n |
| Chord maj/min ≥ 70 % | GuitarSet 0.58 (player 03 held out: 0.43) | no |
| Singing / R&B | no labelled data | not validated |

The decoder fix removes a real defect, but templates over chroma remain the limit on real
voicings: even the per-beat best template is Gmaj7 for a B7(#9) comp. Reaching the chord and
key targets needs a learned chord model or a front end that suppresses partials and fixed
resonances (NNLS-style), and labelled audio closer to the product's material (sung, produced
music). Candidates and their licenses: `docs/MODELS.md`, "Accuracy candidates".

## Schubert Winterreise (HU33) and the CREMA chord experiment, 2026-10-29

### Production analyzer (`dsp-0.2.1`, Beat This! grid on DirectML) and tagger on Winterreise

24 songs, baritone and piano, recorded 1933, mono 22.05 kHz. Independent of every model in
use (not in Beat This!'s, AudioSet's or CREMA's training data, as far as published). No beat
annotation exists, so only downbeats are scored for rhythm.

| Key (MIREX) | Chord maj/min | Chord full | Downbeat F (DSP → Beat This!) |
|---|---|---|---|
| **0.87** (20 of 24 exact; misses are relative/neighbouring keys, e.g. A minor → C major) | **0.67** | 0.51 | 0.18 → 0.58 |

Tagger (`uv run python tools/eval_tagger.py`, thresholds and rules unchanged):

| Label | Piece level @0.5 / @0.2 | 10 s windows @0.5 / @0.2 | Window AUC |
|---|---|---|---|
| **Singing** (24 songs; 695 windows with voice, 115 piano-only) | recall 0.04 / **1.00** | recall 0.001 / 0.67, false positives 0 / 0.9 % | 0.99 |
| Piano | recall 0.08 / 0.83 | recall 0.004 / 0.12 | 1.00 (2 negatives) |
| Classical | recall 0.00 / 0.04 | — | — |
| Speech (none present) | false positives 4 % / **46 %** of songs | 0.1 % / 2.7 % of windows | — |

Reading: the tagger ranks singing almost perfectly (AUC 0.99) but its scores on this old,
band-limited recording stay around 0.35, so singing is shown as *uncertain* on every song and
*detected* on one. Speech is shown as uncertain on almost half of the songs — a false positive
the user may need to reject. One performance by one singer is too narrow to call singing
"validated"; it is now measured. With these 24 pieces Singing meets the pre-set "evaluated"
rule (≥ 5 pieces each way, pooled); `tagger.EVALUATED` was **not** changed (it changes the
tagger identity and the UI's wording; proposed for approval).

### CREMA chord model (bmcfee/crema, BSD-2-Clause) — experiment (integration: next section)

- **Source and license:** `training/chords/resources/{model.h5, model_spec.pkl, pump.pkl}` at
  commit `d46b867` (2019), verified by Git blob hash; the repository license (BSD-2-Clause,
  © 2017 Brian McFee) covers the committed weights; no separate weights license exists.
  Training data: Isophonics, Billboard, RWC-Pop, uspop2002 (McFee & Bello, ISMIR 2017) —
  disjoint from GuitarSet, Winterreise and our synthetic set.
- **TensorFlow could not be used:** Windows Application Control blocks TensorFlow's DLL on
  the reference machine (and numba's). The policy was not bypassed. Instead the Keras 2.2.2
  network (BatchNorm → 5×5 conv → 1×216 conv (72) → 2 × BiGRU(128, `reset_after=False`, hard
  sigmoid) → root/bass/pitch heads → 170-class chord tag) was re-implemented in NumPy from
  the plain-data spec and the HDF5 weights, and an ONNX graph (opset 17, 2.1 MB) was built
  from the same weights with `onnx.helper`. ONNX vs NumPy: max |Δ| 4.9e-6, identical argmax
  on all 51,681 frames. There is no TensorFlow reference run; correctness rests on the
  documented Keras semantics, the two independent implementations agreeing, and the
  musically correct output (e.g. B7–E7–B7–F#7 on the B blues the DSP analyzer reads as one
  Gmaj7).
- **Front end:** pumpp's harmonic CQT (44.1 kHz, hop 4096, C1, 6 octaves × 36 bins,
  harmonics 1 and 2, log magnitude) via librosa, run in the isolated venv with a pure-Python
  stand-in for numba. Production would need a NumPy re-implementation of this CQT (librosa
  cannot be a dependency: numba is blocked and heavy).
- **Runtime (reference machine):** CPU: 0.17–0.19 s for 10 minutes of audio, +68 MiB peak.
  DirectML: strict session works, all nodes on DirectML (no CPU fallback), max |Δ| vs CPU
  5.4e-6, but **45 s per 10 minutes** — the bidirectional GRUs run step by step on the GPU —
  so this model belongs on CPU. librosa CQT front end: 14.6 s for 80 minutes of audio.

Chord accuracy, same scoring as above (CREMA's estimates outside maj/min count as misses;
CREMA labels per frame at 10.8 frames/s, no beat synchronisation):

| Data | n | maj/min: production → CREMA | full: production → CREMA | CREMA better / worse (±0.02) |
|---|---|---|---|---|
| GuitarSet comps, player 00 | 12 | 0.70 → **0.85** | 0.37 → 0.65 | 10 / 1 |
| GuitarSet comps, player 03 (held out for our decoder) | 10 | 0.43 → **0.62** | 0.29 → 0.52 | 9 / 1 |
| Winterreise HU33 (voice + piano) | 24 | 0.67 → 0.68 | 0.51 → 0.57 | 10 / 9 |
| Synthetic benchmark | 13 | 0.86 → **0.94** | 0.72 → 0.87 | 6 / 7 |

Regressions: clean synthetic pop pieces lose 0.02–0.04 (frame-level instead of beat-level
boundaries); `03_Jazz3-137-Eb_comp` drops to 0.00 (Bb7/E7 alternation against a Pachelbel
progression in Eb); nine Winterreise songs drop by more than 0.02 (largest D911-18,
0.58 → 0.35). Gains: R&B sevenths with
inversions 0.50 → 0.74, sax/violin R&B 0.74–0.86 → 0.97–0.98, the waltz 0.68 → 0.95, and
most jazz/funk comps.

With CREMA, chord maj/min would be ≥ 0.70 on GuitarSet player 00, synthetic and (at 0.68)
just below on Winterreise; the held-out GuitarSet player stays below (0.62). Integration
needs the NumPy CQT front end with a parity test against librosa, pinned hashes, an ADR,
beat-synchronous smoothing, and key estimation from its chord output; it is proposed, not
done.

## CREMA chord integration (experimental, opt-in, ADR-0014), 2026-10-29

CREMA now runs inside the analysis job when `--chord-engine crema` is set and the pinned
export is installed; the DSP recognizer stays the default and the fallback. Results from
`tools/bench_synthetic.py --chord-model` and `tools/eval_real_audio.py --beat-model
--chord-model` (reports `test-reports/synthetic_bench_crema.json`,
`test-reports/real_audio_eval_crema.json`; beat grid = Beat This! on DirectML, as in
production).

**Development vs held-out data.** Decoding and key evidence were chosen on the synthetic set
and GuitarSet player 00 only. GuitarSet player 03, Winterreise HU33 and MusicNet are held
out; nothing was changed after looking at them.

### Front-end parity (NumPy HCQT vs pumpp 0.6.0 + librosa 0.10.2.post1)

Same samples into both (`librosa.load` at 44.1 kHz), all 61 evaluation files (13 synthetic,
24 GuitarSet, 24 Winterreise; 80 min of real audio):

| | synthetic | real |
|---|---|---|
| mean \|Δ\| (dB) | 0.0008 | 0.0009 |
| max \|Δ\| where reference > −60 dB | 1.5 | 8.1 |
| CREMA frame argmax agreement (min / mean) | 1.000 / 1.000 | 0.992 / 0.9994 |

The large differences sit in the first and last frame of a file in the lowest bins near the
−80 dB floor: an edge effect of the different half-band filters (soxr `soxr_hq` in librosa,
a 129-tap Kaiser FIR here) with zero padding. On the unit-test signal the difference is
≤ 0.08 dB wherever the reference is above −20 dB. The ONNX export rebuilt by
`tools/export_crema.py` is bit-identical in output to the experiment's graph.

### Decoding and key variants (maj/min chord overlap; key MIREX score)

| Variant | Synthetic (dev) | GS p00 (dev) | GS p03 (held out) | Winterreise (held out) |
|---|---|---|---|---|
| DSP production `dsp-0.2.1` | 0.859 | 0.699 | 0.432 | 0.673 |
| CREMA per-frame argmax | 0.943 | 0.848 | 0.613 | 0.688 |
| **CREMA beat-mean argmax (chosen)** | **0.956** | **0.863** | **0.614** | **0.680** |
| CREMA beat HMM, stay 0.5 / 0.85 | 0.939 / 0.920 | 0.818 / 0.772 | 0.483 / 0.463 | 0.581 / 0.548 |
| Hybrid: geometric mean CREMA × DSP per beat (fixed, untuned) | 0.909 | 0.839 | 0.516 | 0.744 |

Smoothing on top of CREMA's BiGRU output hurts at every stay probability tried. The hybrid
lost on both development sets and is not used, although it is the best variant on
Winterreise (chords 0.744, key 0.904): choosing it would mean selecting on held-out data. It
is recorded as a candidate to test on a new held-out set.

Key evidence from the model (with beat-mean chords): K1 = CREMA chords as the tonic evidence;
K2 = also CREMA's pitch-class activations instead of the DSP chroma profile.

| Key | Synthetic (dev) | GS p00 (dev) | GS p03 | Winterreise | MusicNet (n = 7) |
|---|---|---|---|---|---|
| DSP production | 0.892 | 0.713 | 0.404 | 0.867 | 0.800 |
| K1 | 0.892 | 0.733 | 0.554 | 0.833 | 0.686 |
| **K2 (chosen on dev)** | 0.892 | **0.804** | 0.471 | 0.812 | 0.829 |

### Production configuration vs the DSP analyzer, per item

| Data | n | maj/min | full | better / worse (±0.02) | key | key better / worse |
|---|---|---|---|---|---|---|
| Synthetic (dev) | 13 | 0.859 → **0.956** | 0.718 → 0.875 | 6 / 0 | 0.892 → 0.892 | 0 / 0 |
| GuitarSet p00 comps (dev) | 12 | 0.699 → **0.863** | 0.366 → 0.668 | 10 / 1 | 0.713 → 0.804 (24) | 5 / 1 |
| GuitarSet p03 comps (held out) | 10 | 0.432 → 0.614 | 0.289 → 0.509 | 9 / 1 | 0.404 → 0.471 (24) | 7 / 3 |
| Winterreise HU33 (held out) | 24 | 0.673 → 0.680 | 0.514 → 0.575 | 10 / 9 | 0.867 → 0.812 | 2 / 3 |
| MusicNet (held out, key only) | 7 | — | — | — | 0.800 → 0.829 | 1 / 1 |

Regressions: `00_Funk3-112-C#_comp` 0.93 → 0.81; `03_Jazz3-137-Eb_comp` 0.49 → 0.00 (most of
its reference chords are rootless voicings such as `D#:maj7(*1)/5`, which the maj/min rule
excludes, so only a few seconds are scored; CREMA hears Bb7/E7 there); Winterreise D911-18
0.58 → 0.36, D911-17 0.65 → 0.57, D911-10 0.90 → 0.83, D911-14 0.63 → 0.56, D911-15
0.46 → 0.41 (nine songs worse by more than 0.02). Key: three Winterreise songs (D911-07, -15,
-18) and two GuitarSet p03 takes (Funk1-114-Ab, Funk2-119-G) lose the exact key; one
GuitarSet p00 solo and one MusicNet movement (2678) drop to a related key.

**Acceptance target (chord maj/min ≥ 0.70): not achieved on independent data.** Held-out
results are 0.614 (GuitarSet player 03) and 0.680 (Winterreise). The target is met only on
the development sets (synthetic 0.956, GuitarSet player 00 0.863), which do not count as
validation. The key target (≥ 0.80) is likewise not met on GuitarSet p03 (0.471).

### Resources (reference machine, CPU)

- **Front end + model, all real files (119 min):** HCQT incl. FFmpeg decode 41.8 s
  (3.5 s per 10 min), ONNX 2.4 s (0.2 s per 10 min); front-end Python heap peak ≤ 23 MiB per
  file. The librosa front end took 14.6 s for 80 min (1.8 s per 10 min, without decode).
- **10 min through the API and a real worker** (`test_long_audio`, model on): chord step
  3.5 s of 19.4 s total; worker peak 320 MiB (202 MiB at 1 min; +118 MiB for 9 more minutes,
  i.e. frame-rate features of all analyzers). The job estimate adds 400 MiB.
- **Chunking:** the GRUs' hard-sigmoid gates saturate, so state carries over minutes. Over
  80 min of concatenated evaluation features, 4096-frame chunks with 256 frames of context
  agreed with whole-sequence inference on only 96.4 % of frames; 16384-frame chunks with
  2048 frames of context agreed on 99.65 %. Pieces up to 25 min run whole (as the research
  implementation does); one 20480-frame run commits ~215 MiB (76 MiB per 10 min).

## HTDemucs research-only evaluation, 2026-11-13

Protocol, license findings and the owner's research-only decision:
`docs/SEPARATION_EVAL_PROTOCOL.md`. Model: `htdemucs` (checkpoint `955717e8`), network exported
to ONNX (`tools/export_htdemucs.py`), STFT and inverse STFT in NumPy. Tool:
`tools/eval_htdemucs.py`. Reference machine: Ryzen 7 3700X, RX 5700 XT, 23.9 GiB RAM.

**Research only.** The weights have no license grant. Nothing here authorizes editing with,
publishing or distributing these stems; the engine refuses both purposes for this model.

### Correctness

| Check | Result | Threshold | |
|---|---|---|---|
| ONNX on CPU vs PyTorch (complete upstream forward, one generated 7.8 s segment) | 86.7 / 87.1 / 88.1 / 70.6 dB (drums, bass, other, vocals) | ≥ 40 dB | pass |
| Determinism on CPU (two runs) | bit-identical | identical | pass |
| DirectML, default session (fused graph), strict | runs without error, **output wrong**: −85 dB vs CPU, values in the thousands | ≥ 40 dB | **fail** |
| DirectML with `ep.dml.disable_graph_fusion=1`, strict, profiled | 70.3 dB vs CPU (worst stem); 1,246 kernel events, none outside DirectML; repeatable | ≥ 40 dB, no stray node | pass |
| Re-sum error ‖mix − Σ stems‖/‖mix‖ | −32.4 dB generated audio; BabySlakh median −31.6 dB, worst −26.2 dB | ≤ −20 dB | pass |
| Output length = input length | every run | equal | pass |

DirectML is therefore usable only with graph fusion off, and only behind the separator's own
gate: the first audible segment runs strict and profiled on DirectML and again on CPU; DirectML
is kept only at ≥ 40 dB with no stray node, otherwise the run continues on CPU and the job
result says why (`model.backend_report`). An available backend proved nothing here: the
default DirectML session loaded, ran and returned finite numbers that were wrong.

### Speed and memory

| | CPU | DirectML (fusion off) |
|---|---|---|
| One 7.8 s segment (STFT included) | 2.5 to 2.6 s | 0.55 s |
| 10 minutes of generated audio, wall | 282 s (real-time factor 0.47) | 75 s (0.125), including a 7.8 s one-off verification |
| 1 minute, wall | 28 s (0.47) | 12 s (0.21) |
| Worker peak committed memory (Job Object) | 2.7 GiB | 3.5 GiB (the one-off CPU verification is the peak) |
| Process peak RSS, 1 min → 10 min | 3,222 → 3,224 MiB (+0.1%) | 3,170 → 3,259 MiB (+2.8%) |
| Peak dedicated VRAM, 1 min → 10 min | n/a | 2,514 → 2,514 MiB |

- Budgets: 4 GiB per worker and 6.5 GiB VRAM are met; memory does not grow with duration (limit
  +10%).
- **With ONNX Runtime's default CPU memory settings the worker was killed at its 4 GiB limit**
  (5.4 GiB committed). The model is opened with the memory pattern and the CPU arena off:
  3.1 GiB committed, about 10% slower per segment. The CPU numbers above are with that setting.
- BabySlakh quality set on CPU: 62.3 min of audio in 29.6 min (0.46 to 0.50 per track).

### Cancellation, timeout, recovery (real worker process, `pytest -m research`)

- Cancel at 20% progress with a 6 s grace period: the worker stopped by itself at the next
  segment boundary in 2.9 s; state `cancelled`, no result, staging folder gone.
- With the 1 s grace period of the test settings the worker did not reach a boundary in time
  and was force-killed (1.1 s); the engine removed the leftovers. **A CPU segment takes about
  2.5 s and the default grace is 3 s: cooperative cancellation is not guaranteed on CPU.**
- Timeout (8 s forced): worker killed, job `failed` with "timed out", staging folder gone. A new
  job on the same project then succeeds.
- `local_edit` and `publishing` requests for this model fail in the worker with the license
  reason. Every stem's provenance carries the license snapshot that blocks publishing.
- **Follow-up 2026-11-14.** Measured gaps between cancellation checks: CPU segment 2.7 to
  2.8 s on generated audio and about 3.5 s inside a job on a real recording; first DirectML
  segment (session, strict profiled run, CPU parity run) 6.7 s. Both exceed the 3 s default
  grace period, so a worker that was about to stop was killed instead. The model now declares
  `cancel_latency_s = 12` and the engine waits `cancel_grace_s` plus that before a forced kill.
  With the tests' 1 s grace period the CPU job now stops by itself at the segment boundary
  (`pytest -m research`). A hung worker is still killed, 12 s later than before. Cancellation
  inside a segment (aborting the ONNX run) was not implemented.

### BabySlakh (16 kHz, mono, MIDI-rendered, no vocals): NOT evidence for real recordings

Metric: NumPy SDR and SI-SDR (`xsample.separation.metrics`), **not** museval BSS-Eval and not
comparable to published numbers. The model input is the sum of the reference stems, resampled
to 44.1 kHz and duplicated to stereo: band-limited at 8 kHz, dual mono, synthetic instruments,
all outside the model's training conditions. HTDemucs's 800 extra training songs are
undisclosed, so "unseen by the model" cannot be proven. Stems are mapped as drums
(`is_drum`), bass (`inst_class: Bass`) and other (everything else); there is no vocal
reference. The sum of the stems matches `mix.wav` at −50 dB or better; the resampling round
trip alone scores ≥ 40 dB on every reference.

Development set (Track00001 to 00005, DirectML; used to choose overlap):

| Overlap | drums SDR | bass SDR | other SDR | time |
|---|---|---|---|---|
| 0.25 | 10.06 | 7.11 | 10.41 | 1.0× |
| 0.50 | 10.25 | 7.27 | 10.56 | 1.45× |

Chosen and frozen: overlap 0.25 (upstream default). CPU and DirectML gave the same
development numbers to two decimals before a parser fix; after it only DirectML was rerun.

Quality set (Track00006 to 00020, CPU, overlap 0.25, run once):

| Stem | Tracks | SDR median | SDR worst | SI-SDR median | SI-SDR worst | Median of 1 s windows | Mix as the estimate (SDR median) |
|---|---|---|---|---|---|---|---|
| drums | 15 | 10.68 | 2.73 (Track00019) | 10.30 | 1.91 | 11.06 | −7.56 |
| bass | 14 | **4.79** | **−0.50** (Track00019) | 3.04 | −19.06 | 5.87 | −6.06 |
| other | 15 | 9.22 | 3.44 (Track00010) | 8.77 | 2.53 | 10.10 | 3.36 |

- Bass is the weak stem: 5 of 14 tracks are below 3 dB (0.09, 0.36, 0.05, 2.63, −0.50) and four
  are above 10 dB. Track00017 has a silent bass reference and is not scored for bass.
- Vocals output (no vocal exists in the data), energy relative to the mix: median −36.5 dB,
  worst −12.3 dB. In the worst track a clearly audible part of the instruments is put in
  "vocals".
- **Timing alignment (criterion: 0 samples on every stem): not met.** 37 of 44 scored stems
  are at 0. Seven bass stems are off by −1, −1, −1, −1, +1, +2 and +3 samples at 44.1 kHz
  (at most 68 µs); drums and other are at 0 on every track. Six of the seven are stems with
  SDR below 5.5 dB, where the correlation peak of a low-frequency estimate is broad, but one
  has SDR 12.3 dB, so this is not only measurement noise. Not explained further.
- Segment joins (criterion: largest step at a join ≤ 99th percentile of the stem's steps):
  exceeded in 20 of 60 stems (largest ratio 2.35). The criterion is uninformative as written:
  control points half a hop away from every join exceed it in 21 of 60 (largest 2.91). Joins
  do not stand out from the control; no join artifact was shown, and none was ruled out by
  listening.
- Dual-mono input: the two output channels differ by up to −21.4 dB of a stem's energy.
- Upstream's inverse STFT attenuates the first and last 1,536 samples (35 ms) of each segment's
  spectrogram branch; reproduced exactly. Overlap-add hides it inside a file, not in the first
  35 ms of a file.

### Bass lag investigation, 2026-11-14 (development tracks 1 to 5 and synthetic signals only)

The quality set (tracks 6 to 20) was not rerun or inspected for this. The protocol's criterion
(0 samples on every stem) stays **failed as written**; it is not changed after the fact.

- Signal chain without the network (STFT, inverse STFT) on a 55 Hz tone: lag 0.
- The model given each track's **bass alone**: lag 0 on all five tracks (SDR 38.6 to 40.0 dB).
  The sum of the four estimates against the mix: lag 0 on all five. There is no delay in the
  chunking, the overlap-add or the model's handling of bass content.
- Full mixes: lag 0 on four tracks, -1 on Track00003 (bass SDR 7.1 dB), as on 2026-11-13.
  The correlation peak is nearly flat: on Track00003 the value at lag 0 is 99.956% of the
  peak; within +/-3 samples it stays above 99.4% on every track. One sample is 0.023 ms; a
  bass fundamental lasts 200 to 1,000 samples.
- Lag per 5 s window scatters in both directions on every track (mostly -3 to +4, single
  windows to -21 and +10). Track00003 leans early (most windows -1 to -3); the other four
  centre on 0. A fixed delay would give the same value in every window.
- The estimate's error is anti-correlated with the bass reference (-0.18 to -0.42: the bass
  is under-estimated) and correlated with the `other` reference (0.13 to 0.34: leakage).
- Synthetic: a bass plus an interferer at the same pitch with random phase, at 5 dB SDR, moves
  the correlation peak by -11 to +38 samples. Adding the true accompaniment, scaled to the
  measured SDR, to the reference moves it by 0 on all five tracks, so plain leakage of the
  accompaniment does not explain the shift; the model's own low-frequency error does.
- Reading: the 1 to 3 sample figures are a property of the bass **estimate** (a small phase
  error at low frequencies when other instruments overlap), not a timing fault of the
  pipeline. Which part of the model produces it was not isolated. A whole-track correlation
  peak is too blunt for a low-SDR bass stem; a future protocol should state a tolerance or use
  a broadband test signal. Audibility was not tested by listening.

### What was not measured

- Real recordings with reference stems, vocals, lead/backing vocals: nothing. One real
  recording without stems was separated on 2026-11-14 (last section); that gives performance
  and levels only.
- Listening tests: none. Artifacts are described only by the numbers above.
- museval BSS-Eval; `htdemucs_ft`; shifts; other models for comparison.
- DirectML on any other GPU or driver. The fused-graph failure may be specific to this one.

## First real-recording editing test, 2026-11-13/14 (automated checks; nobody listened)

Input: one user recording, MP3 (LAME 3.100), 48 kHz stereo, 51.000 s, about 143 kbit/s, decodes
without errors, peak +0.16 dBFS (2 samples above full scale), -17.1 LUFS. The original's
SHA-256 was the same before and after. Outputs are in the user's evaluation folder
(`%LOCALAPPDATA%\X-Sample\evaluations\2026-11-13-enhanced-storm`), not in Git. Editing was
driven through the built UI with Playwright; the expected result was computed separately from
an FFmpeg decode of the original and the clip list.

| Check | Result |
|---|---|
| Import (UI upload) | 2.1 s job; working copy identical to an independent FFmpeg decode (max difference 0.0); stored original hash equals the source |
| Waveform | drawn for both channels; served peaks equal the exact min/max of the covered blocks (worst error 1.5e-5) |
| Playback | playhead advanced 5.59 s in 5.60 s of wall time; the 16-bit preview equals the expected mix within 1 LSB, lag 0. Heard by nobody |
| Split, trim, move, slice, place, gain -6 dB | manifest positions as requested; previews and exports match |
| Mute, solo | preview equals the expected mix in both states (within 1 LSB, lag 0) |
| Undo, redo | 10 steps back to the empty timeline and forward again; every intermediate state identical |
| Save, close, reopen; engine restart | project identical (only `revision`, `modified_at` differ after Save); undo history kept; file verification ok |
| Export WAV 24-bit, 16-bit, float | 2,253,626 frames = expected; lag 0; max difference 1.3e-7 (24-bit), 3.05e-5 (16-bit), 4.2e-8 (float); 0.14 to 0.51 s render time, 37 MiB worker |
| Export at 0 dB | 2 samples hard-clipped at full scale and reported (`clipped_samples: 2`); UI shows a warning |
| Research separation (48 kHz resampled to 44.1 kHz with `--resample`) | DirectML: 51 s in 16.1 s (0.32x), parity 80.3 dB, 2,514 MiB VRAM, worker peak 3.5 GiB. CPU: 31.6 s (0.62x), 209 CPU-seconds, 2.7 GiB. DirectML and CPU stems agree at 75.6 to 92.6 dB. Stem levels re mix: drums -1.2, bass -8.3, other -12.4, vocals -26.0 dB; re-sum -35.9 dB. **No accuracy statement: no reference stems, and the recording is not the kind of music the model was built for** |

Problems found (none fixed here; the application was not changed to pass this test):
- **Pause is a stop.** The button reads "Pause" but playback restarts from where it began.
- **No whole-mix export in the UI.** A selection lives inside one clip; the full timeline can
  only be exported through the API (`kind: selection`, start 0, end = length).
- **A clip can only be moved to a position inside a clip.** Clicking empty timeline clears the
  selection, so "Move clip to playhead" is disabled there; the command box (`move the clip to
  16 s`) works. No drag-to-move, no numeric playhead entry, no snapping.
- **Cuts are hard edges.** No fade or crossfade at clip boundaries; here the steps at the cuts
  (0.001 to 0.032) were below the file's ordinary sample-to-sample steps, so no click is
  predicted for this material, but nothing prevents one elsewhere.
- **Gain, mute and solo exist per track only**, not per clip. No limiter or normalisation.
- **Undo merges every consecutive change to one track** (mute, unmute, solo, gain) into one
  step, whatever the field and however far apart in time.
- The preview is rendered whole and downloaded before playback starts (9.8 MB for 51 s).
- The waveform blanks and refetches on every width change; `favicon.ico` answers 404 (a
  console error on every load); the idle UI polls `/api/jobs` about 3.4 times a second.
