"""Which register did the model sing in? Pitch and the tagger's voice classes per vocal stem.

    uv run python tools/eval_register.py --out <file.json> <stem.wav> [<stem.wav> ...]

For each stem: the median sung pitch and its 10th/90th percentiles (YIN, voiced frames only),
and the PANNs AudioSet scores "Male singing" and "Female singing" averaged over the windows
where "Singing" is the stronger of singing/silence. Both are indications: pitch does not
decide a voice's gender (a low female voice and a high male voice overlap around A3-E4) and
the tagger's scores are not calibrated probabilities. Nothing here is a listening judgement.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.analysis import tagger
from xsample.config import default_data_dir
from xsample.generation import vocals

SINGING, MALE, FEMALE = 27, 32, 33  # AudioSet class indices


class _Spy:
    """Wraps the tagger's session to keep the raw 527-class output of every window."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.raw: list[np.ndarray] = []

    def run(self, feeds: dict[str, Any]) -> Any:
        out = self.inner.run(feeds)
        self.raw.append(np.asarray(out[0], np.float32)[0])
        return out


def note(hz: float) -> str:
    midi = 69 + 12 * math.log2(hz / 440.0)
    m = round(midi)
    return f"{vocals.NAMES[m % 12]}{m // 12 - 1}"


def pitch(mono: np.ndarray, rate: int) -> dict[str, Any]:
    y = vocals.resample(mono, rate, 16000)
    f0 = vocals.yin(y, 16000)
    f = f0[f0 > 0]
    if len(f) < 10:
        return {"voiced_frames": len(f)}
    p10, p50, p90 = np.percentile(f, [10, 50, 90])
    return {"voiced_frames": len(f), "median": note(p50), "p10": note(p10), "p90": note(p90),
            "median_hz": round(float(p50), 1)}  # fmt: skip


def voice_scores(mono: np.ndarray, rate: int, models: Path) -> dict[str, Any]:
    y = vocals.resample(mono, rate, 32000).astype(np.float32)
    stream = tagger.LogMelStream()
    mel = np.concatenate([stream.push(y), stream.finish()])
    t = tagger.Tagger(models, "cpu")
    try:
        spy = _Spy(t)
        tagger.predict_windows(mel, spy)
    finally:
        t.close()
    raw = np.stack(spy.raw)
    sung = raw[raw[:, SINGING] > 0.1]
    if len(sung) == 0:
        return {"sung_windows": 0}
    return {"sung_windows": len(sung), "male_singing": round(float(sung[:, MALE].mean()), 3),
            "female_singing": round(float(sung[:, FEMALE].mean()), 3)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("stems", type=Path, nargs="+")
    args = ap.parse_args()
    models = default_data_dir() / "models"
    rows = []
    for path in args.stems:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        row = {"file": str(path), **pitch(mono, rate), **voice_scores(mono, rate, models)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        args.out.write_text(json.dumps(rows, indent=1), "utf-8")


if __name__ == "__main__":
    main()
