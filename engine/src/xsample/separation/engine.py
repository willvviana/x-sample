"""Model-agnostic, streaming separation: any `Separator` plugs in without engine changes.

The engine owns chunking, overlap-add, progress, cancellation and the re-sum error. A model
only has to turn one fixed-length segment into stems. Memory is O(segment): input is read
segment by segment and each finished span is handed to a sink straight away, so it does not
grow with the track length (the v0.3.0 requirement). Positions are integer samples.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from xsample.separation.rights import LicenseEvidence
from xsample.separation.stems import validate_stem_name

Audio = NDArray[np.float32]  # (channels, samples)
MAX_OVERLAP = 0.75


class Cancelled(Exception):
    """Raised between segments when the job was cancelled."""


@dataclass(frozen=True)
class SeparatorInfo:
    id: str
    version: str
    stems: tuple[str, ...]
    sample_rate: int
    channels: int
    segment_samples: int
    default_overlap: float
    identity: str  # hash of the weights, or "builtin:..." when there are none
    license: LicenseEvidence
    backend: str = "cpu"  # the backend this instance runs on
    backends: tuple[str, ...] = ("cpu",)  # backends the model can be opened on
    ram_bytes: int = 0  # worker RAM beyond the streaming buffers, for job budgeting
    vram_bytes: int = 0  # dedicated GPU memory when opened on a GPU backend
    # Longest time the model can spend between two cancellation checks (loading plus
    # one segment). The job is only killed after the grace period plus this.
    cancel_latency_s: float = 0.0
    test_double: bool = False  # never offered as a product model

    def __post_init__(self) -> None:
        for s in self.stems:
            validate_stem_name(s)
        if len(set(self.stems)) != len(self.stems) or not self.stems:
            raise ValueError("stems must be unique and non-empty")
        if self.segment_samples < 2 or self.channels < 1 or self.sample_rate < 1:
            raise ValueError("invalid separator geometry")
        if not 0.0 <= self.default_overlap <= MAX_OVERLAP:
            raise ValueError("default_overlap out of range")
        if self.cancel_latency_s < 0.0:
            raise ValueError("cancel_latency_s is negative")
        if "cpu" not in self.backends or self.backend not in self.backends:
            raise ValueError("backends must include cpu and the active backend")


class Separator(Protocol):
    info: SeparatorInfo

    def separate(self, segment: Audio) -> dict[str, Audio]:
        """`segment` is (channels, segment_samples); return one array of that shape per stem."""
        ...


class AudioSource(Protocol):
    length: int  # samples per channel

    def read(self, start: int, count: int) -> Audio:
        """(channels, count) samples from `start`; positions past the end are zeros."""
        ...


class StemSink(Protocol):
    def write(self, stem: str, samples: Audio) -> None:
        """Consecutive, in-order spans of one stem; (channels, n)."""
        ...


class ArraySource:
    def __init__(self, audio: Audio) -> None:
        if audio.ndim != 2:
            raise ValueError("audio must be (channels, samples)")
        self._audio = audio
        self.length = int(audio.shape[1])

    def read(self, start: int, count: int) -> Audio:
        out = np.zeros((self._audio.shape[0], count), dtype=np.float32)
        end = min(start + count, self.length)
        if end > start:
            out[:, : end - start] = self._audio[:, start:end]
        return out


class CollectingSink:
    """Keeps every stem in memory. For tests and short clips only."""

    def __init__(self) -> None:
        self._parts: dict[str, list[Audio]] = {}

    def write(self, stem: str, samples: Audio) -> None:
        self._parts.setdefault(stem, []).append(samples.copy())

    def stems(self) -> dict[str, Audio]:
        return {k: np.concatenate(v, axis=1) for k, v in self._parts.items()}


@dataclass(frozen=True)
class SeparationReport:
    samples: int
    segments: int
    segment_samples: int
    hop_samples: int
    overlap: float
    resum_error_db: float | None  # 10*log10(|mix - sum(stems)|^2 / |mix|^2); None for silence


def plan(length: int, segment: int, overlap: float) -> tuple[int, int]:
    """(hop, number of segments) for a signal of `length` samples."""
    if not 0.0 <= overlap <= MAX_OVERLAP:
        raise ValueError(f"overlap must be within 0..{MAX_OVERLAP}")
    hop = max(1, int(segment * (1.0 - overlap)))
    if length <= 0:
        return hop, 0
    return hop, max(0, math.ceil((length - segment) / hop)) + 1


def separate_stream(
    separator: Separator,
    source: AudioSource,
    sink: StemSink,
    *,
    overlap: float | None = None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> SeparationReport:
    info = separator.info
    seg = info.segment_samples
    ov = info.default_overlap if overlap is None else overlap
    hop, count = plan(source.length, seg, ov)
    n = source.length

    # Triangular weights (never zero) make the overlap-add a normalised average.
    window = np.minimum(np.arange(1, seg + 1), np.arange(seg, 0, -1)).astype(np.float64)
    acc: dict[str, NDArray[np.float64]] = {
        s: np.zeros((info.channels, seg), dtype=np.float64) for s in info.stems
    }
    wsum = np.zeros(seg, dtype=np.float64)
    err = 0.0
    sig = 0.0

    for i in range(count):
        if cancelled is not None and cancelled():
            raise Cancelled
        start = i * hop
        x = source.read(start, seg)
        if x.shape != (info.channels, seg):
            raise ValueError(f"source returned {x.shape}, expected {(info.channels, seg)}")
        y = separator.separate(x)
        if set(y) != set(info.stems):
            raise ValueError(f"separator returned stems {sorted(y)}, expected {sorted(info.stems)}")
        for s in info.stems:
            if y[s].shape != (info.channels, seg):
                raise ValueError(f"stem {s} has shape {y[s].shape}")
            if not np.isfinite(y[s]).all():
                raise ValueError(f"stem {s} contains NaN or infinite samples")
            acc[s] += y[s].astype(np.float64) * window
        wsum += window

        last = i == count - 1
        emit = (n - start) if last else hop  # samples that no later segment will touch
        total = np.zeros((info.channels, emit), dtype=np.float64)
        for s in info.stems:
            part = acc[s][:, :emit] / wsum[:emit]
            total += part
            sink.write(s, part.astype(np.float32))
        mix = x[:, :emit].astype(np.float64)
        err += float(np.sum((mix - total) ** 2))
        sig += float(np.sum(mix**2))

        if not last:
            for s in info.stems:
                acc[s] = np.concatenate(
                    [acc[s][:, hop:], np.zeros((info.channels, hop), dtype=np.float64)], axis=1
                )
            wsum = np.concatenate([wsum[hop:], np.zeros(hop, dtype=np.float64)])
        if progress is not None:
            progress((i + 1) / count)

    resum = None if sig <= 0.0 else 10.0 * math.log10(max(err, 1e-30) / sig)
    return SeparationReport(n, count, seg, hop, ov, resum)
