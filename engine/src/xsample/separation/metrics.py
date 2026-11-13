"""Separation quality metrics in NumPy: SDR, SI-SDR, windowed medians and timing lag.

These are plain energy ratios against a reference stem. They are not `museval`'s BSS-Eval
(no allowed distortion filter), so the numbers are not comparable to published SDR tables;
every report that uses them must say so (docs/SEPARATION_EVAL_PROTOCOL.md).

Audio is `(channels, samples)`; all channels count as one signal.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

Audio = npt.NDArray[np.floating]

# Below this the denominator is numerical noise: the ratio is reported as infinite.
_TINY = 1e-20


def _pair(reference: Audio, estimate: Audio) -> tuple[npt.NDArray[np.float64], ...]:
    if reference.shape != estimate.shape:
        raise ValueError(f"shapes differ: {reference.shape} and {estimate.shape}")
    if reference.size == 0:
        raise ValueError("empty signal")
    return reference.astype(np.float64).ravel(), estimate.astype(np.float64).ravel()


def _db(signal: float, error: float) -> float:
    if signal <= _TINY:
        return math.nan  # a silent reference has no ratio; callers skip and count these
    if error <= _TINY:
        return math.inf
    return 10.0 * math.log10(signal / error)


def sdr(reference: Audio, estimate: Audio) -> float:
    """10·log10(‖s‖² / ‖s - ŝ‖²) in dB. NaN for a silent reference, inf for an exact match."""
    s, e = _pair(reference, estimate)
    return _db(float(s @ s), float((s - e) @ (s - e)))


def si_sdr(reference: Audio, estimate: Audio) -> float:
    """Scale-invariant SDR (zero-mean, reference scaled to best fit the estimate), in dB."""
    s, e = _pair(reference, estimate)
    s = s - s.mean()
    e = e - e.mean()
    energy = float(s @ s)
    if energy <= _TINY:
        return math.nan
    target = (float(e @ s) / energy) * s
    kept = float(target @ target)
    if kept <= _TINY:
        return -math.inf  # the estimate carries nothing of the reference
    return _db(kept, float((e - target) @ (e - target)))


def windowed_median(
    metric: Callable[[Audio, Audio], float],
    reference: Audio,
    estimate: Audio,
    sample_rate: int,
    window_s: float = 1.0,
    silence_db: float = -60.0,
) -> tuple[float, int, int]:
    """Median of `metric` over consecutive windows: (median, windows used, windows skipped).

    A window is skipped when its reference is silent (RMS under `silence_db` dBFS): a ratio
    against silence says nothing. The median is NaN when every window was skipped.
    """
    if reference.shape != estimate.shape:
        raise ValueError(f"shapes differ: {reference.shape} and {estimate.shape}")
    size = max(1, round(window_s * sample_rate))
    floor = 10.0 ** (silence_db / 20.0)
    values: list[float] = []
    skipped = 0
    for start in range(0, reference.shape[-1] - size + 1, size):
        ref = reference[..., start : start + size]
        if float(np.sqrt(np.mean(np.square(ref, dtype=np.float64)))) < floor:
            skipped += 1
            continue
        values.append(metric(ref, estimate[..., start : start + size]))
    return (float(np.median(values)) if values else math.nan, len(values), skipped)


def best_lag(reference: Audio, estimate: Audio, max_lag: int) -> int:
    """Samples by which `estimate` is late against `reference` (negative: early), |lag| ≤ max_lag.

    The lag that maximises the cross-correlation of the channel sums. 0 when either is silent.
    """
    if reference.shape != estimate.shape:
        raise ValueError(f"shapes differ: {reference.shape} and {estimate.shape}")
    if max_lag < 0:
        raise ValueError("max_lag is negative")
    s = reference.astype(np.float64).reshape(-1, reference.shape[-1]).sum(axis=0)
    e = estimate.astype(np.float64).reshape(-1, estimate.shape[-1]).sum(axis=0)
    n = s.size
    if not s.any() or not e.any():
        return 0
    size = 1 << (2 * n - 1).bit_length()
    # corr[k] = Σ e[t + k]·s[t]: its peak is at the delay of e.
    corr = np.fft.irfft(np.fft.rfft(e, size) * np.conj(np.fft.rfft(s, size)), size)
    span = min(max_lag, n - 1)
    lags = np.arange(-span, span + 1)
    return int(lags[int(np.argmax(corr[lags % size]))])
