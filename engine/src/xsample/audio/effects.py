"""Track effects for the mix: equaliser, compressor, delay, reverb, pan.

Every function here is stateless: it takes a stretch of audio that begins `history` frames
before the part that is wanted (and, for the equaliser, ends `LOOKAHEAD` frames after it) and
returns the processed stretch. The renderer reads that context around each chunk, so a
preview that starts in the middle of the piece sounds the same as that region of the export,
and nothing has to be carried from one chunk to the next.

Settings are plain dictionaries (`project.model.Effects.model_dump()`), so a render plan can
be handed to a worker as JSON.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]

EQ_TAPS = 1023  # linear-phase FIR; its delay of 511 frames is compensated by the renderer
LOOKAHEAD = EQ_TAPS // 2
MAX_DELAY_HISTORY_S = 6.0
COMP_HISTORY_S = 1.0
COMP_HOP_HZ = 200  # the level is measured in 5 ms steps on a grid fixed to the timeline
COMP_ATTACK_S, COMP_RELEASE_S, COMP_KNEE_DB = 0.010, 0.150, 6.0
REVERB_PREDELAY_S = 0.015


def is_neutral(fx: dict[str, Any] | None) -> bool:
    """True when the settings change nothing (the renderer then skips the effect chain)."""
    if not fx:
        return True
    eq, comp = fx.get("eq") or {}, fx.get("compressor") or {}
    return (
        all(abs(float(eq.get(k, 0.0))) < 1e-6 for k in ("low_db", "mid_db", "high_db"))
        and not comp.get("enabled", False)
        and float((fx.get("delay") or {}).get("mix", 0.0)) <= 0.0
        and float((fx.get("reverb") or {}).get("mix", 0.0)) <= 0.0
    )


def reverb_seconds(size: float) -> float:
    """Decay time (to -60 dB) for a room size between 0 and 1."""
    return 0.6 + 2.4 * max(0.0, min(1.0, size))


def history_frames(fx: dict[str, Any], rate: int) -> int:
    """Frames of earlier audio the chain needs to produce a correct first frame."""
    need = LOOKAHEAD
    if (fx.get("compressor") or {}).get("enabled"):
        need = max(need, int(COMP_HISTORY_S * rate))
    delay = fx.get("delay") or {}
    if float(delay.get("mix", 0.0)) > 0:
        need = max(need, _echoes(delay, rate)[1])
    reverb = fx.get("reverb") or {}
    if float(reverb.get("mix", 0.0)) > 0:
        need = max(need, int((reverb_seconds(float(reverb.get("size", 0.5))) + 0.05) * rate))
    return need + LOOKAHEAD


def lookahead_frames(fx: dict[str, Any], rate: int) -> int:
    """Frames of later audio the chain needs to produce a correct last frame."""
    # The compressor interpolates towards the next level step, which the equaliser must
    # already have computed exactly.
    extra = 3 * max(1, rate // COMP_HOP_HZ) if (fx.get("compressor") or {}).get("enabled") else 0
    return LOOKAHEAD + extra


def _fft_convolve(x: F32, kernel: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Full convolution of every channel of x (frames, ch) with kernel (taps,) or (taps, ch)."""
    n = len(x) + len(kernel) - 1
    size = 1 << (n - 1).bit_length()
    spectrum = np.fft.rfft(x.astype(np.float64), size, axis=0)
    response = np.fft.rfft(kernel, size, axis=0)
    if response.ndim == 1:
        response = response[:, None]
    return np.fft.irfft(spectrum * response, size, axis=0)[:n]


@functools.lru_cache(maxsize=32)
def _eq_kernel(rate: int, low_db: float, mid_db: float, high_db: float) -> npt.NDArray[np.float64]:
    """A low shelf (250 Hz), a wide bell (1 kHz) and a high shelf (4 kHz) as one FIR."""
    freqs = np.fft.rfftfreq(4096, 1.0 / rate)
    safe = np.maximum(freqs, 1.0)
    gain_db = (
        low_db / (1.0 + (safe / 250.0) ** 2)
        + mid_db * np.exp(-0.5 * np.log2(safe / 1000.0) ** 2)
        + high_db / (1.0 + (4000.0 / safe) ** 2)
    )
    impulse = np.fft.irfft(10.0 ** (gain_db / 20.0), 4096)
    centred = np.roll(impulse, EQ_TAPS // 2)[:EQ_TAPS]
    return np.asarray(centred * np.hanning(EQ_TAPS), dtype=np.float64)


def equalise(x: F32, rate: int, eq: dict[str, Any]) -> F32:
    """Same length as x; the first and last `LOOKAHEAD` frames are not exact."""
    kernel = _eq_kernel(
        rate,
        round(float(eq.get("low_db", 0.0)), 2),
        round(float(eq.get("mid_db", 0.0)), 2),
        round(float(eq.get("high_db", 0.0)), 2),
    )
    full = _fft_convolve(x, kernel)
    return full[LOOKAHEAD : LOOKAHEAD + len(x)].astype(np.float32)


def compress(x: F32, rate: int, comp: dict[str, Any], first_frame: int) -> F32:
    """A stereo-linked compressor. `first_frame` is the timeline position of x[0]; levels are
    measured on a grid fixed to the timeline so that chunking does not move them."""
    hop = max(1, rate // COMP_HOP_HZ)
    threshold = float(comp.get("threshold_db", -18.0))
    ratio = max(1.0, float(comp.get("ratio", 3.0)))
    makeup = float(comp.get("makeup_db", 0.0))
    lead = (-first_frame) % hop  # frames before the first full grid step
    body = x[lead:]
    steps = len(body) // hop
    if steps == 0:
        return x * np.float32(10.0 ** (makeup / 20.0))
    power = np.mean(body[: steps * hop].astype(np.float64) ** 2, axis=1)
    level = 10.0 * np.log10(np.maximum(power.reshape(steps, hop).mean(axis=1), 1e-12))
    over = level - threshold
    slope = 1.0 - 1.0 / ratio
    knee = COMP_KNEE_DB
    reduction = np.where(
        over <= -knee / 2,
        0.0,
        np.where(over >= knee / 2, over * slope, slope * (over + knee / 2) ** 2 / (2 * knee)),
    )
    attack = 1.0 - np.exp(-1.0 / (COMP_ATTACK_S * COMP_HOP_HZ))
    release = 1.0 - np.exp(-1.0 / (COMP_RELEASE_S * COMP_HOP_HZ))
    smooth = np.empty(steps)
    state = 0.0
    for i, target in enumerate(reduction.tolist()):
        state += (attack if target > state else release) * (target - state)
        smooth[i] = state
    centres = lead + hop * (np.arange(steps) + 0.5)
    gain_db = makeup - np.interp(np.arange(len(x)), centres, smooth)
    return x * (10.0 ** (gain_db / 20.0)).astype(np.float32)[:, None]


def _echoes(delay: dict[str, Any], rate: int) -> tuple[list[tuple[int, float]], int]:
    """(offset in frames, level) of every audible echo, and the history they reach back."""
    step = max(1, round(float(delay.get("time_ms", 350.0)) / 1000.0 * rate))
    feedback = max(0.0, min(0.85, float(delay.get("feedback", 0.35))))
    limit = int(MAX_DELAY_HISTORY_S * rate)
    echoes, level, k = [], 1.0, 1
    while level > 1e-3 and k * step <= limit:
        echoes.append((k * step, level))
        level *= feedback
        k += 1
    return echoes, (echoes[-1][0] if echoes else 0)


def echo(x: F32, rate: int, delay: dict[str, Any]) -> F32:
    """The echoes only (no dry signal), already scaled by the mix."""
    wet = np.zeros_like(x)
    for offset, level in _echoes(delay, rate)[0]:
        if offset < len(x):
            wet[offset:] += x[: len(x) - offset] * np.float32(level)
    return wet * np.float32(max(0.0, min(1.0, float(delay.get("mix", 0.0)))))


@functools.lru_cache(maxsize=8)
def _reverb_kernel(rate: int, size: float) -> npt.NDArray[np.float64]:
    """A stereo impulse response: decaying noise, the high band decaying twice as fast.

    The noise comes from a fixed seed, so the reverb is the same on every machine and run."""
    seconds = reverb_seconds(size)
    n = int(seconds * rate)
    rng = np.random.default_rng(20261115)
    noise = rng.standard_normal((n, 2))
    spectrum = np.fft.rfft(noise, axis=0)
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    high = 1.0 / (1.0 + (3000.0 / np.maximum(freqs, 1.0)) ** 4)
    bright = np.fft.irfft(spectrum * high[:, None], n, axis=0)
    dark = noise - bright
    t = np.arange(n)[:, None] / rate
    tail = dark * np.exp(-6.9 * t / seconds) + bright * np.exp(-6.9 * t / (0.5 * seconds))
    tail[: int(0.004 * rate)] *= np.linspace(0.0, 1.0, int(0.004 * rate))[:, None]
    tail /= np.sqrt(np.sum(tail**2, axis=0, keepdims=True))  # unit energy per channel
    pre = np.zeros((int(REVERB_PREDELAY_S * rate), 2))
    return np.vstack([pre, tail])


def reverberate(x: F32, rate: int, reverb: dict[str, Any]) -> F32:
    """The reverberation only (no dry signal), already scaled by the mix."""
    kernel = _reverb_kernel(rate, round(max(0.0, min(1.0, float(reverb.get("size", 0.5)))), 2))
    wet = _fft_convolve(x, kernel)[: len(x)]
    return (wet * max(0.0, min(1.0, float(reverb.get("mix", 0.0))))).astype(np.float32)


def pan_gains(pan: float) -> tuple[float, float]:
    """Balance: the centre leaves both channels alone, a side turns the other one down."""
    p = max(-1.0, min(1.0, pan))
    return (1.0 if p <= 0 else 1.0 - p), (1.0 if p >= 0 else 1.0 + p)


def process(x: F32, rate: int, fx: dict[str, Any], first_frame: int) -> F32:
    """The whole chain on a stereo stretch: equaliser, compressor, then delay and reverb
    added to the result. Same length as x."""
    out = x
    eq = fx.get("eq") or {}
    if any(abs(float(eq.get(k, 0.0))) >= 1e-6 for k in ("low_db", "mid_db", "high_db")):
        out = equalise(out, rate, eq)
    comp = fx.get("compressor") or {}
    if comp.get("enabled"):
        out = compress(out, rate, comp, first_frame)
    delay, reverb = fx.get("delay") or {}, fx.get("reverb") or {}
    wet: F32 | None = None
    if float(delay.get("mix", 0.0)) > 0:
        wet = echo(out, rate, delay)
    if float(reverb.get("mix", 0.0)) > 0:
        tail = reverberate(out, rate, reverb)
        wet = tail if wet is None else wet + tail
    return out if wet is None else out + wet
