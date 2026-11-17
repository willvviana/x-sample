"""Do the sung words match the lyrics? Whisper on vocal stems, against the supplied lyrics.

    uv run python tools/eval_asr.py --out <folder> --stem <spec> [--stem <spec> ...]
        [--threads 8] [--no-full]

A `<spec>` is either an `eval_vocals.py` output folder (every `lead-*`, `backing-*` and
`lead_nogate-*` stem in it, with its `backing.wav` as the instrumental control) or a take
folder of a project (`generated/<id>` with `take.json` + `take.wav`; the composition take it
was sung over is the control).

For each stem and each section with lyrics, the stem is cut to the section (0.4 s lead-in,
1.5 s tail, as the engine gates it), resampled to 16 kHz mono and transcribed by whisper.cpp
with no prompt (a prompt with the lyrics would bias the result). The transcript is compared
with the lyrics after normalisation (lower case, no punctuation, no Whisper annotations such
as "[Music]" or "♪"): word error rate (WER) and character error rate (CER), with the
substitutions, omissions (deletions) and insertions listed. Controls, transcribed the same way:
the instrumental backing cut to the same sections, and the stem's sections without lyrics.
Any words there are hallucinations (or, for an ungated stem, singing where none was asked).

The whole stem is also transcribed with word timestamps, and the recognised words are
aligned to the whole lyric sequence: a matched word sung outside its own section shows a
placement problem, and the first matched word of each section gives the delay after the
section starts. Whisper's word times are approximate (about 0.1-0.5 s), so this measures
placement in sections, not timing against the beat.

CPU time and peak working set of every whisper-cli run are recorded. Whisper is weaker on
singing than on speech: a high WER is evidence against the words being sung, not proof; a low
one is evidence for, not a judgement of how natural the voice sounds. Evaluation only: this
tool is not part of the engine and runs whisper-cli as its own process.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import subprocess
import tempfile
import time
import unicodedata
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.config import default_data_dir
from xsample.generation import vocals

# Pinned (owner's approval 2026-11-17): the release asset and the model, checked by SHA-256.
WHISPER_RELEASE = "b5454"  # = v1.9.5, github.com/ggml-org/whisper.cpp/releases
WHISPER_ZIP_SHA256 = "6ba69e3482d7826214f90a6a9c84ca07782aec1e1d0c6a7c30c994fd5d816ccb"
MODEL = "ggml-large-v3-turbo-q5_0.bin"  # huggingface.co/ggerganov/whisper.cpp @ 5359861
MODEL_SHA256 = "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"
LEAD_IN_S, TAIL_S = 0.4, 1.5
RATE = 16000


def paths(data: Path) -> tuple[Path, Path]:
    cli = data / "runtimes" / f"whisper.cpp-{WHISPER_RELEASE}" / "Release" / "whisper-cli.exe"
    model = data / "models" / "whisper" / MODEL
    return cli, model


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- text --------------------------------------------------------------------------------------


def normalise(text: str) -> list[str]:
    """Words for scoring: Whisper's annotations removed, lower case, letters/digits/apostrophes."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", text)
    text = unicodedata.normalize("NFKC", text).replace("’", "'").lower()  # noqa: RUF001
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment: ("ok"|"sub"|"del"|"ins", ref word, hyp word)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def errors(ref: list[str], hyp: list[str]) -> dict[str, Any]:
    ops = align(ref, hyp)
    count = {k: sum(1 for o in ops if o[0] == k) for k in ("ok", "sub", "del", "ins")}
    chars = align(list(" ".join(ref)), list(" ".join(hyp)))
    char_err = sum(1 for o in chars if o[0] != "ok")
    return {
        "ref_words": len(ref),
        "hyp_words": len(hyp),
        "wer": round((count["sub"] + count["del"] + count["ins"]) / max(1, len(ref)), 3),
        "cer": round(char_err / max(1, len(" ".join(ref))), 3),
        "correct": count["ok"],
        "substitutions": [f"{r}->{h}" for k, r, h in ops if k == "sub"],
        "omissions": [r for k, r, _ in ops if k == "del"],
        "insertions": [h for k, _, h in ops if k == "ins"],
    }


# --- whisper-cli -------------------------------------------------------------------------------


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_bytes(proc: subprocess.Popen[bytes]) -> int:
    """Peak working set of a finished child (its handle stays open until Popen is collected)."""
    c = _Counters()
    c.cb = ctypes.sizeof(c)
    handle = int(proc._handle)  # type: ignore[attr-defined]
    ok = ctypes.WinDLL("psapi").GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize) if ok else -1


@dataclass
class Whisper:
    cli: Path
    model: Path
    threads: int
    runs: list[dict[str, Any]] = field(default_factory=list)

    def transcribe(self, audio: np.ndarray, words: bool = False) -> dict[str, Any]:
        """Mono 16 kHz float audio -> {"text", "segments": [(t0, t1, text)]} + resources."""
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "in.wav"
            sf.write(wav, audio, RATE, subtype="PCM_16")
            out = Path(tmp) / "out"
            args = [str(self.cli), "-m", str(self.model), "-f", str(wav), "-l", "en",
                    "-t", str(self.threads), "-oj", "-of", str(out), "-np"]  # fmt: skip
            if words:
                args += ["-ml", "1", "-sow"]
            started = time.monotonic()
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            _out, err = proc.communicate(timeout=1800)
            wall = time.monotonic() - started
            peak = _peak_bytes(proc)
            if proc.returncode != 0:
                raise RuntimeError(err.decode("utf-8", "replace")[-800:])
            data = json.loads((out.with_suffix(".json")).read_text("utf-8", errors="replace"))
        segs = [
            (s["offsets"]["from"] / 1000.0, s["offsets"]["to"] / 1000.0, s["text"])
            for s in data.get("transcription", [])
        ]
        run = {"audio_s": round(len(audio) / RATE, 2), "wall_s": round(wall, 2),
               "peak_mb": round(peak / 2**20, 1), "words_mode": words}  # fmt: skip
        self.runs.append(run)
        return {"text": " ".join(t.strip() for _, _, t in segs).strip(), "segments": segs, **run}


# --- inputs ------------------------------------------------------------------------------------


@dataclass
class Stem:
    name: str
    wav: Path
    control: Path | None
    sections: list[dict[str, Any]]  # name, start_s, end_s, lines
    gated: bool
    seed: int | None = None
    voice: str = ""
    kind: str = ""
    bpm: float | None = None


def _mono16(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return vocals.resample(audio.mean(axis=1), rate, RATE).astype(np.float32)


def stems_from(spec: Path) -> list[Stem]:
    if (spec / "take.json").is_file():
        meta = json.loads((spec / "take.json").read_text("utf-8"))
        comp = meta.get("composition") or {}
        control = spec.parent / str(comp.get("composition_id", "")) / "take.wav"
        kind = str(meta.get("vocal_kind", ""))
        return [Stem(name=f"{spec.parent.parent.name}/{kind or 'vocal'}", wav=spec / "take.wav",
                     control=control if control.is_file() else None,
                     sections=comp["sections"], gated=True, seed=meta.get("seed"),
                     voice=str(meta.get("voice", "")), kind=kind,
                     bpm=comp.get("bpm"))]  # fmt: skip
    report = json.loads((spec / "report.json").read_text("utf-8"))
    comp = report["composition"]
    lyrics = (spec / "lyrics.txt").read_text("utf-8")
    blocks = dict(vocals.blocks(lyrics))
    # The eval tool sent [Verse] to the theme and [Chorus] to the peak, by role.
    sections = []
    for s in comp["sections"]:
        tag = {"theme": "Verse", "peak": "Chorus"}.get(s["role"])
        sections.append({**s, "lines": list(blocks.get(tag, [])) if tag else []})
    out = []
    for run in report["runs"]:
        if "file" not in run:
            continue
        variant = run["variant"]
        out.append(Stem(name=f"{spec.name}/{Path(run['file']).stem}", wav=spec / run["file"],
                        control=spec / "backing.wav", sections=sections,
                        gated=variant != "lead_nogate", seed=run["seed"], voice="female",
                        kind=variant, bpm=comp.get("bpm")))  # fmt: skip
    return out


def _cut(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    a = max(0, int((start - LEAD_IN_S) * RATE))
    b = min(len(audio), int((end + TAIL_S) * RATE))
    return audio[a:b]


# --- evaluation --------------------------------------------------------------------------------


def evaluate(stem: Stem, whisper: Whisper, full: bool, controls_done: set[Path]) -> dict[str, Any]:
    audio = _mono16(stem.wav)
    control = _mono16(stem.control) if stem.control is not None else None
    result: dict[str, Any] = {"stem": stem.name, "file": str(stem.wav), "seed": stem.seed,
                              "kind": stem.kind, "gated": stem.gated, "sections": []}  # fmt: skip
    all_ref: list[str] = []
    all_hyp: list[str] = []
    for s in stem.sections:
        ref = normalise(" ".join(s["lines"]))
        heard = whisper.transcribe(_cut(audio, s["start_s"], s["end_s"]))
        hyp = normalise(heard["text"])
        entry: dict[str, Any] = {
            "section": s["name"],
            "lyrics": bool(ref),
            "heard": heard["text"],
            "wall_s": heard["wall_s"],
            "peak_mb": heard["peak_mb"],
        }
        if ref:
            entry.update(errors(ref, hyp))
            all_ref += ref
            all_hyp += hyp
        else:
            entry["words_without_lyrics"] = len(hyp)
        if control is not None and stem.control not in controls_done:
            c = whisper.transcribe(_cut(control, s["start_s"], s["end_s"]))
            entry["control_heard"] = c["text"]
            entry["control_words"] = len(normalise(c["text"]))
        result["sections"].append(entry)
    if stem.control is not None:
        controls_done.add(stem.control)
    result["overall"] = errors(all_ref, all_hyp) if all_ref else None
    if full:
        result["placement"] = placement(stem, audio, whisper)
    return result


def placement(stem: Stem, audio: np.ndarray, whisper: Whisper) -> dict[str, Any]:
    """Matched lyric words against the section they belong to (word timestamps)."""
    heard = whisper.transcribe(audio, words=True)
    hyp: list[tuple[str, float]] = []
    for t0, _t1, text in heard["segments"]:
        hyp += [(w, t0) for w in normalise(text)]
    ref: list[tuple[str, int]] = []
    line_of: list[tuple[int, int]] = []  # (section, line) of every reference word
    for i, s in enumerate(stem.sections):
        for k, line in enumerate(s["lines"]):
            words = normalise(line)
            ref += [(w, i) for w in words]
            line_of += [(i, k)] * len(words)
    ops = align([w for w, _ in ref], [w for w, _ in hyp])
    ri = hi = 0
    inside = outside = 0
    first: dict[int, float] = {}
    line_first: dict[tuple[int, int], float] = {}
    early: list[str] = []
    for kind, _r, _h in ops:
        if kind in ("ok", "sub"):
            sec = stem.sections[ref[ri][1]]
            t = hyp[hi][1]
            if kind == "ok":
                if sec["start_s"] - LEAD_IN_S - 0.5 <= t <= sec["end_s"] + 0.5:
                    inside += 1
                else:
                    outside += 1
                    early.append(f"{ref[ri][0]}@{t:.1f}s (in {sec['name']} "
                                 f"{sec['start_s']:.1f}-{sec['end_s']:.1f})")  # fmt: skip
                first.setdefault(ref[ri][1], t)
                # the line's first recognised word (only when it is the line's first word)
                if ri == 0 or line_of[ri - 1] != line_of[ri]:
                    line_first.setdefault(line_of[ri], t)
            ri += 1
            hi += 1
        elif kind == "del":
            ri += 1
        else:
            hi += 1
    delays = {stem.sections[i]["name"]: round(t - stem.sections[i]["start_s"], 2)
              for i, t in sorted(first.items())}  # fmt: skip
    # Each line against its share of the section (n lines over the section: line k's slot
    # starts k/n of the way in), in beats. Whisper's word times are good to ~0.1-0.5 s.
    lines: list[dict[str, Any]] = []
    if stem.bpm:
        beat = 60.0 / float(stem.bpm)
        for (i, k), t in sorted(line_first.items()):
            s = stem.sections[i]
            n = len(s["lines"])
            slot = s["start_s"] + k * (s["end_s"] - s["start_s"]) / n
            lines.append({"section": s["name"], "line": k + 1,
                          "beats_from_slot": round((t - slot) / beat, 2)})  # fmt: skip
    return {"heard": heard["text"], "matched_inside_section": inside,
            "matched_outside_section": outside, "outside": early[:20],
            "first_word_after_section_start_s": delays, "line_starts": lines,
            "line_start_abs_beats_median": round(float(np.median(
                [abs(x["beats_from_slot"]) for x in lines])), 2) if lines else None,
            "lines_found": f"{len(lines)}/{len(line_of and set(line_of))}",
            "wall_s": heard["wall_s"],
            "peak_mb": heard["peak_mb"]}  # fmt: skip


def _load_estimate(runs: list[dict[str, Any]]) -> float | None:
    """Fixed cost per run (model load etc.): intercept of wall time against audio length."""
    if len(runs) < 3:
        return None
    x = np.array([r["audio_s"] for r in runs])
    y = np.array([r["wall_s"] for r in runs])
    if np.ptp(x) < 1:
        return None
    return round(float(np.polyfit(x, y, 1)[1]), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", type=Path, action="append", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-full", action="store_true")
    args = ap.parse_args()
    data = default_data_dir()
    cli, model = paths(data)
    if sha256(model) != MODEL_SHA256:
        raise SystemExit(f"{model} does not match its pinned SHA-256")
    whisper = Whisper(cli, model, args.threads)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "whisper": {
            "release": WHISPER_RELEASE,
            "zip_sha256": WHISPER_ZIP_SHA256,
            "model": MODEL,
            "model_sha256": MODEL_SHA256,
            "threads": args.threads,
            "device": "cpu",
            "prompt": None,
            "language": "en",
        },
        "stems": [],
    }
    controls: set[Path] = set()
    for spec in args.stem:
        for stem in stems_from(spec):
            r = evaluate(stem, whisper, not args.no_full, controls)
            report["stems"].append(r)
            o = r["overall"] or {}
            print(f"{stem.name}: WER {o.get('wer')} CER {o.get('cer')} "
                  f"heard {[x['heard'][:60] for x in r['sections']]}", flush=True)  # fmt: skip
            runs = whisper.runs
            audio_s = sum(x["audio_s"] for x in runs)
            wall_s = sum(x["wall_s"] for x in runs)
            report["resources"] = {
                "runs": len(runs),
                "audio_s": round(audio_s, 1),
                "wall_s": round(wall_s, 1),
                "peak_mb": max(x["peak_mb"] for x in runs),
                "real_time_factor": round(wall_s / max(1e-9, audio_s), 3),
                "load_s_per_run": _load_estimate(runs),
            }
            (out / "report.json").write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
