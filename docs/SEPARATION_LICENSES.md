# Separation models: license evidence (reviewed 2026-11-05)

Purpose: decide which separation weights may be used for what, without inferring anything
from a repository's code license. Owner policy: do not assume commercial rights; do not use
research-only or license-uncertain weights in commercial publishing workflows; keep any
research evaluation of such weights segregated from production and approved separately.

How to read this:
- **Confirmed** means a primary source (the publisher's own license text or statement) grants
  it. A mirror's claim, a model-card tag that was later removed, or silence is **unresolved**.
- Weights and code are separate rows of evidence. Training-data rights are tracked
  separately, because weights trained on research-only data may inherit that question. None
  of the sources below says whether they do. That is a legal question I cannot answer.
- Everything was read on 2026-11-05 from the pages linked. Pages change; the review date is
  stored with the evidence (`LicenseEvidence.checked_on`).
- Nothing was downloaded. Where a primary page could not be read, the cell says so.

The policy is enforced in code (`xsample.separation.rights`): a model is **cleared** only when
the weights license, commercial use and training-data rights are all confirmed. An uncleared
model needs a recorded owner decision even for local use, and no owner decision can unlock
publishing.

## 1. Evidence table

| Model / checkpoint | Stems | Code license | Weights license | Commercial use | Redistribution | Training data | Generated outputs | Clearance |
|---|---|---|---|---|---|---|---|---|
| **HTDemucs** `htdemucs` ([HF](https://huggingface.co/adefossez/HTDemucs), file `955717e8.safetensors`) | vocals, drums, bass, other | MIT, confirmed ([repo](https://github.com/facebookresearch/demucs)) | **Unresolved.** The model card has no license field or text. The maintainer: "The license of the weights is not clear: MusDB contains some data that were only usable for research purpose." ([fork README](https://github.com/adefossez/demucs)) | Unresolved. "I sadly cannot help granting a license." | Unresolved | MUSDB18-HQ plus 800 extra songs, "not described" | Not addressed | **Unresolved** |
| **HTDemucs-FT** `htdemucs_ft` | same, one fine-tuned model per stem (4× compute) | MIT | Unresolved. Hugging Face threads report an `mit` tag that was later removed, with no maintainer reply ([discussion 2](https://huggingface.co/adefossez/HTDemucs-ft/discussions/2)) | Unresolved | Unresolved | As above | Not addressed | **Unresolved** |
| **HTDemucs-6s** `htdemucs_6s` | adds piano, guitar | MIT | Unresolved, likely restricted. "trained only on Meta internal dataset, which likely means CC-NC-BY" ([fork README](https://github.com/adefossez/demucs)); the maintainer also calls piano weak | Likely non-commercial, not confirmed | Unresolved | Meta internal dataset | Not addressed | **Unresolved (treat as restricted)** |
| **Open-Unmix `umxhq`** ([Zenodo 3370489](https://zenodo.org/records/3370489)) | vocals, drums, bass, other | MIT, confirmed ([repo](https://github.com/sigsep/open-unmix-pytorch)) | **MIT, stated on the Zenodo record** (143.6 MB; four 35.6 MB `.pth` files). The repo README lists no weight license | MIT grant has no field-of-use limit; confirmed by the grant | Confirmed by the grant | Trained on MUSDB18-HQ. MUSDB18 "can only be used for academic purposes" ([dataset page](https://sigsep.github.io/datasets/musdb.html)); its page does not address trained models. **Unresolved** | Not addressed | **Unresolved** (training data) |
| **Open-Unmix `umx`** | 4 stems, 16 kHz band-limited | MIT | Not checked (the repo lists none) | Not checked | Not checked | MUSDB18 (compressed) | Not addressed | **Unresolved** |
| **Open-Unmix `umxl`** | 4 stems | MIT | "only licensed for non-commercial use (CC BY-NC-SA 4.0)" ([repo](https://github.com/sigsep/open-unmix-pytorch)) | **Restricted** | Restricted (share-alike) | Private dataset of compressed stems | Not addressed | **Restricted** |
| **Spleeter** (2 / 4 / 5 stems) ([repo](https://github.com/deezer/spleeter)) | vocals/accompaniment; +drums, bass, other; +piano | MIT, confirmed | **Unresolved.** The README states no model license. A JOSS summary reportedly says the models are MIT; I could not read the paper text, so this is second-hand | Unresolved | Unresolved | Not stated in the README | Not addressed | **Unresolved** |
| **MDX23C / MDX-Net** (ZFTurbo [training repo](https://github.com/ZFTurbo/Music-Source-Separation-Training); UVR bundles) | vocals/other; some 4-stem | MIT for the repo, per its sidebar (license text not captured) | **Unresolved.** The checkpoint list ([pretrained_models.md](https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/main/docs/pretrained_models.md)) states no license for any checkpoint. Third-party repackagers claim MIT; unverified | Unresolved | Unresolved | Mostly "Not stated"; some "trained only on MUSDB18HQ" | Not addressed | **Unresolved** |
| **BS-RoFormer / Mel-Band RoFormer** (viperx, KimberleyJensen) | vocals/other (SDR ≈ 9.7 to 11.0); one "other" | repo MIT (above) | **Unresolved**, as above | Unresolved | Unresolved | "Not stated" | Not addressed | **Unresolved** |
| **Mel-Band RoFormer karaoke** `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` ([jarredou HF](https://huggingface.co/jarredou/aufr33-viperx-karaoke-melroformer-model/tree/main)) | lead vocals vs backing/other | not stated | **Unresolved.** No license seen on the page; a repackager says MIT (second-hand) | Unresolved | Unresolved | Not stated | Not addressed | **Unresolved** |
| **UVR bundled models** ([repo](https://github.com/Anjok07/ultimatevocalremovergui)) | MDX-Net, VR, Demucs, others | GUI code MIT | **None stated for the models.** "UVR's core developers trained all of the models … (except for the Demucs v3 and v4 4-stem models)" | Not addressed | Not addressed | Not described | Not addressed | **Unresolved** |
| **SAM Audio** (Meta, [HF](https://huggingface.co/facebook/sam-audio-large)) | text-prompted isolation, not fixed stems | custom | "SAM License"; the text was not visible to me (gated page). A second-hand summary says commercial use is allowed with restrictions | Unconfirmed | Unconfirmed | Not seen | Not seen | **Unresolved** |

Capability coverage, to be read with the table:
- **Vocals vs instrumental:** every family above.
- **Drums, bass, other:** HTDemucs, Open-Unmix, Spleeter, MDX23C. Drum sub-stems (kick, snare,
  toms, hi-hat, cymbals) exist as community fine-tunes (DrumSep) with no license statement.
- **Piano, guitar:** HTDemucs-6s (weak, likely non-commercial), Spleeter 5-stem.
- **Lead vs backing vocals:** only the Roformer/UVR karaoke class, with no license evidence.
- **Further instruments:** nothing with a license trail.

## 2. What is established and what is not

**Confirmed**
- All code licenses above are MIT, from the repositories' own pages (the licence texts of two
  repos were not captured, only their sidebar labels).
- The Open-Unmix `umxhq` weights carry an MIT license on their Zenodo record (a publisher
  statement).
- `umxl` weights are non-commercial (CC BY-NC-SA 4.0).

**Unresolved**
- Commercial rights in HTDemucs, Spleeter, MDX/Roformer and karaoke weights: no primary
  grant found, and for HTDemucs the maintainer says the question is open and cannot be
  answered by them.
- Whether weights trained on research-only data (MUSDB18, "academic purposes") may be used
  commercially. This applies to HTDemucs, `umxhq`, the MUSDB-only MDX/SCNet models, and
  probably more. No source here addresses it.
- Whether any of these licenses addresses generated outputs. None of the sources does.

**Not established anywhere:** a separation model with a complete, confirmed chain
(weights license, commercial use, training-data rights). I did not find one.

## 3. Consequences for the project

- **Local, personal editing** is allowed once you record a decision (`owner_waivers`) for a
  given model. The UI shows the clearance state.
- **Publishing** (requirement 14) is blocked in code for anything derived from a stem whose
  model is not cleared, and no owner decision can lift that block. Recording the evidence
  here and in each stem's provenance is what makes the block automatic.
- **Research evaluation** of an uncleared model (for example HTDemucs or `umxhq` to judge
  quality) needs a separate approval and stays out of production: results and any exported
  files are marked as research output.
- The separation workflows the product needs ("remove the vocals", "replace the drums",
  lead/backing vocals) cannot be shipped for publishing until a cleared model exists. That is
  a core requirement and is not downgraded to optional.

## 4. Ways to reach a cleared model (none done yet)

1. **Ask the rights holders for written terms**, which only you can send: Meta/the Demucs
   maintainer (weights; the maintainer says they cannot grant), Inria for the Open-Unmix
   weights (is MIT intended to cover MUSDB-trained weights commercially?), Deezer for the
   Spleeter models, and the Roformer/MDX authors. I can draft the messages. I have not sent
   anything.
2. **Get a legal opinion** on commercial use of weights trained on research-only data. This is
   a legal judgement, not something I can settle.
3. **Train or fine-tune a model on data we can license**, for example Slakh2100 (CC BY 4.0,
   MIDI-rendered), your own stems and recordings, and synthetic mixes. This is a large effort,
   and training a competitive separator is not feasible on the RX 5700 XT (no CUDA, 8 GB);
   it would need rented compute, which is an opt-in cost and a separate decision. Quality
   would start below the research models.
4. **Use SAM Audio** if its license text, once read, is clear. It is large, so it may not fit
   the 8 GB reference GPU. Unverified.
