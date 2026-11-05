"""Chord recognition with the CREMA structured chord model (McFee & Bello, ISMIR 2017).

Experimental and opt-in (`EngineSettings.chord_engine = "crema"`, ADR-0014); the DSP
recognizer in harmony.py stays the default and the fallback. The model is bmcfee/crema at
commit d46b867 (BSD-2-Clause, weights in that repository), rebuilt as an ONNX graph from its
Keras HDF5 weights by tools/export_crema.py without TensorFlow. Its input is the harmonic
CQT of hcqt.py (a NumPy re-implementation of the model's pumpp/librosa front end).

The model outputs per 93 ms frame: 170 chord classes (12 roots x 14 qualities, N, X), root,
bass and pitch-class activations. Classes are mapped to X-Sample's vocabulary by summing
probabilities (maj6 -> maj; min6, minmaj7 -> min; 7, maj7, min7 as is); qualities outside the
vocabulary (aug, dim, dim7, hdim7, sus2, sus4) and X are left out and the rest renormalised.
Decoding over the beat grid (DECODING) was chosen on development data only (docs/EVALUATION.md).

Only CPU is used: DirectML runs the graph without fallback but the sequential GRUs make it
~200x slower than the CPU on the reference GPU. This module never imports onnxruntime, so
importing it is safe in the API process.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from xsample.analysis import hcqt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

MODEL_ID = "crema-chord-d46b867"
REGISTRY_ID = "crema-chord"
DISPLAY_NAME = "CREMA structured chord model (d46b867)"
FILE = "crema_chord.onnx"
SOURCE_URL = "https://github.com/bmcfee/crema/tree/d46b867"
LICENSE = (
    "BSD-2-Clause (bmcfee/crema, Copyright (c) 2017, Brian McFee; the weights are part of "
    "the repository). Trained on Isophonics, Billboard, RWC-Pop and uspop2002 annotations."
)
# SHA-256 and size of the ONNX graph built by tools/export_crema.py from model.h5
# (SHA-256 08b80e5b648e743c89284e9bc0b12b993dad1129157a75e0de70e076b0b8a235). The export is
# deterministic; this is the trust root, not registry.json.
PINNED: tuple[str, int] = (
    "21a6ea796b0a42da2775ed6f3419f1a3e50cf3527a96094ed489d21324179253",
    2_118_013,
)

FRAME_S = hcqt.HOP / hcqt.SAMPLE_RATE
_ROOT_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_CREMA_QUALITIES = (
    "7",
    "aug",
    "dim",
    "dim7",
    "hdim7",
    "maj",
    "maj6",
    "maj7",
    "min",
    "min6",
    "min7",
    "minmaj7",
    "sus2",
    "sus4",
)
# The model's label encoder order (sklearn classes_: sorted strings).
CLASSES: tuple[str, ...] = tuple(
    sorted([f"{r}:{q}" for r in _ROOT_NAMES for q in _CREMA_QUALITIES] + ["N", "X"])
)
QUALITY_MAP = {
    "maj": "maj",
    "maj6": "maj",
    "min": "min",
    "min6": "min",
    "minmaj7": "min",
    "7": "7",
    "maj7": "maj7",
    "min7": "min7",
}
VOCAB_QUALITIES = ("maj", "min", "7", "maj7", "min7")
# Chord tones of X-Sample's vocabulary (also harmony.QUALITIES, the DSP templates).
INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
}
# X-Sample states: (root, quality) in harmony.CHORD_LABELS order, then no-chord.
STATES: tuple[tuple[int, str] | None, ...] = (
    *((r, q) for q in VOCAB_QUALITIES for r in range(12)),
    None,
)
NO_CHORD_STATE = len(STATES) - 1

# Decoding, chosen on development data only (synthetic benchmark + GuitarSet player 00;
# docs/EVALUATION.md): the mean frame probability per beat, argmax. A beat-level HMM on top
# (stay 0.5-0.95) was worse on both development sets; the BiGRU output is already smooth.
DECODING = "beat"
STAY = 0.7  # only used by "beat-viterbi"
# Inference in bounded chunks with context on both sides for the bidirectional GRUs. Their
# hard-sigmoid gates saturate, so state can carry over minutes: with 256 frames of context,
# 4096-frame chunks agreed with whole-sequence inference on only 96.4 % of frames (80 min of
# evaluation audio). Pieces up to 25 min therefore run whole, as in the research
# implementation; longer ones in 25 min chunks with 3.2 min of context (99.65 % agreement).
# One 20480-frame run commits ~215 MiB.
CHUNK_FRAMES = 16384  # 25.4 min
CONTEXT_FRAMES = 2048  # 3.2 min


def _mapping() -> F32:
    m = np.zeros((len(CLASSES), len(STATES)), np.float32)
    for i, name in enumerate(CLASSES):
        if name == "N":
            m[i, NO_CHORD_STATE] = 1.0
            continue
        root, _, quality = name.partition(":")
        mapped = QUALITY_MAP.get(quality)
        if mapped is not None:
            m[i, STATES.index((_ROOT_NAMES.index(root), mapped))] = 1.0
    return m


MAPPING = _mapping()


def identity() -> str:
    """Model file plus everything that changes the decoded chords."""
    rules = repr((sorted(QUALITY_MAP.items()), DECODING, STAY, CHUNK_FRAMES, CONTEXT_FRAMES))
    return f"{MODEL_ID}:{PINNED[0][:16]}:{hashlib.sha256(rules.encode()).hexdigest()[:8]}"


def model_file(models_dir: Path) -> Path:
    return models_dir / REGISTRY_ID / FILE


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_INSTALLED: dict[Path, tuple[int, int, bool]] = {}


def installed(models_dir: Path) -> bool:
    """Whether the pinned file is present (hash checked once per size/mtime)."""
    path = model_file(models_dir)
    try:
        st = path.stat()
    except OSError:
        return False
    cached = _INSTALLED.get(path)
    if cached is not None and cached[:2] == (st.st_size, st.st_mtime_ns):
        return cached[2]
    ok = st.st_size == PINNED[1] and sha256_file(path) == PINNED[0]
    _INSTALLED[path] = (st.st_size, st.st_mtime_ns, ok)
    return ok


def load_verified(models_dir: Path) -> bytes:
    data = model_file(models_dir).read_bytes()
    if len(data) != PINNED[1] or hashlib.sha256(data).hexdigest() != PINNED[0]:
        raise ValueError(f"{FILE} does not match the pinned SHA-256")
    return data


class ChordModelCancelledError(Exception):
    pass


@dataclass
class ChordModelOutput:
    """Frame-level model output mapped to X-Sample's vocabulary (frame i starts at i*FRAME_S)."""

    states: F32  # (T, len(STATES)) probabilities, rows sum to 1
    bass: F32  # (T, 13) bass pitch class, 12 = no chord
    pitch: F32  # (T, 12) pitch-class activations (sigmoid)


class ChordRecognizer:
    """Strict CPU ONNX session. Runs in a worker process only."""

    def __init__(self, models_dir: Path) -> None:
        from xsample.runtime.adapters import get_adapter

        self._session: Any = get_adapter("cpu").create_session(
            load_verified(models_dir), strict=True
        )

    def predict(
        self,
        features: F32,
        progress: Callable[[float], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> ChordModelOutput:
        n = len(features)
        tag = np.zeros((n, len(CLASSES)), np.float32)
        bass = np.zeros((n, 13), np.float32)
        pitch = np.zeros((n, 12), np.float32)
        starts = list(range(0, n, CHUNK_FRAMES))
        for done, a in enumerate(starts):
            if cancelled is not None and cancelled():
                raise ChordModelCancelledError
            z = min(n, a + CHUNK_FRAMES)
            lo, hi = max(0, a - CONTEXT_FRAMES), min(n, z + CONTEXT_FRAMES)
            out = self._session.run({"cqt_mag": np.ascontiguousarray(features[lo:hi])})
            tag[a:z] = out[0][a - lo : z - lo]
            pitch[a:z] = out[1][a - lo : z - lo]
            bass[a:z] = out[3][a - lo : z - lo]
            if progress is not None:
                progress((done + 1) / len(starts))
        return map_output(tag, bass, pitch)

    def close(self) -> None:
        self._session = None


def map_output(tag: F32, bass: F32, pitch: F32) -> ChordModelOutput:
    states = tag @ MAPPING
    total = states.sum(axis=1, keepdims=True)
    # A frame whose mass is all outside the vocabulary (e.g. a clear diminished chord) has
    # no usable evidence: spread it evenly so the decoder's neighbours decide.
    states = np.where(total > 1e-6, states / np.maximum(total, 1e-6), 1.0 / len(STATES))
    return ChordModelOutput(states.astype(np.float32), bass, pitch)


@dataclass
class DecodedChord:
    start: float
    end: float
    state: int
    bass: int | None
    confidence: float


def segment_bounds(beats: F64, duration: float) -> F64:
    """Beat-synchronous segments as in harmony.recognise_chords (0.5 s grid without beats)."""
    if len(beats) >= 4:
        bounds = np.concatenate([[0.0], beats[beats > 0], [duration]])
    else:
        bounds = np.arange(0.0, duration + 0.5, 0.5)
    out: F64 = np.unique(np.clip(bounds, 0.0, duration))
    return out


def decode(
    model: ChordModelOutput,
    beats: F64,
    duration: float,
    method: str = DECODING,
    stay: float = STAY,
) -> list[DecodedChord]:
    """Chord segments from frame probabilities.

    "frame": per-frame argmax. "beat": mean probability per beat segment, argmax.
    "beat-viterbi": beat segments decoded with a stay/change HMM over the mean log-probability.
    """
    n = len(model.states)
    if n == 0 or duration <= 0:
        return []
    if method == "frame":
        times = np.minimum(np.arange(n + 1) * FRAME_S, duration)
        spans = [(i, i + 1) for i in range(n)]
        seg_probs = model.states.astype(np.float64)
    else:
        times = segment_bounds(beats, duration)
        spans, seg_probs = segment_probs(model, times)
    if method == "beat-viterbi":
        path = _viterbi(np.log(seg_probs + 1e-9), stay)
    elif method in ("frame", "beat"):
        path = [int(i) for i in np.argmax(seg_probs, axis=1)]
    else:
        raise ValueError(f"unknown decoding {method!r}")
    out: list[DecodedChord] = []
    for i, state in enumerate(path):
        a, z = spans[i]
        start, end = float(times[i]), float(times[i + 1])
        conf = float(seg_probs[i, state])
        bass = _bass_for(model.bass[a:z].mean(axis=0), state)
        # Like the DSP recognizer, a bass change (inversion) starts a new segment.
        if out and out[-1].state == state and out[-1].bass == bass:
            prev = out[-1]
            w_prev, w = prev.end - prev.start, end - start
            prev.confidence = (prev.confidence * w_prev + conf * w) / max(w_prev + w, 1e-9)
            prev.end = end
        else:
            out.append(DecodedChord(start, end, state, bass, conf))
    return out


def segment_probs(model: ChordModelOutput, bounds: F64) -> tuple[list[tuple[int, int]], F64]:
    """Frame spans and mean state probabilities of the segments between `bounds`: frames
    whose centre lies in the segment, at least the nearest frame."""
    n = len(model.states)
    spans = []
    for a, z in itertools.pairwise(bounds):
        fa = min(max(int(np.ceil(a / FRAME_S - 0.5)), 0), n - 1)
        fz = int(np.ceil(z / FRAME_S - 0.5))
        spans.append((fa, max(fa + 1, min(fz, n))))
    states = model.states.astype(np.float64)
    probs: F64 = np.array([states[a:z].mean(axis=0) for a, z in spans]).reshape(-1, len(STATES))
    return spans, probs


def _bass_for(mean: F32, state: int) -> int | None:
    label = STATES[state]
    if label is None:
        return None
    root, quality = label
    pc = int(np.argmax(mean))
    tones = {(root + iv) % 12 for iv in INTERVALS[quality]}
    # An inversion is reported only when the bass head agrees with a chord tone.
    return pc if pc < 12 and pc in tones and mean[pc] > 0.5 else root


def _viterbi(logp: F64, stay: float) -> list[int]:
    n, k = logp.shape
    trans = np.full((k, k), np.log((1.0 - stay) / (k - 1)))
    np.fill_diagonal(trans, np.log(stay))
    score = logp[0].copy()
    back = np.zeros((n, k), dtype=np.int64)
    for i in range(1, n):
        m = score[:, None] + trans
        back[i] = np.argmax(m, axis=0)
        score = m[back[i], np.arange(k)] + logp[i]
    path = [int(np.argmax(score))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    return path


def decoding_label() -> str:
    """Human-readable decoding rule, reported with every model result."""
    if DECODING == "beat-viterbi":
        return f"beat-synchronous HMM over mean frame probabilities, stay {STAY}"
    if DECODING == "beat":
        return "beat-synchronous mean of frame probabilities, argmax"
    return "per-frame argmax"
