"""Streaming harmonic constant-Q transform: the CREMA chord model's input features.

A NumPy re-implementation of what the model's pump computes (pumpp 0.6 `HCQTMag` over
librosa 0.10 `cqt`): 44.1 kHz, hop 4096, fmin C1, 6 octaves x 36 bins, harmonics 1 and 2,
magnitude in dB relative to each harmonic's maximum with an 80 dB floor; output
(frames, 216, 2) float32. librosa is not a dependency: its multirate algorithm is followed
step by step (early downsampling, per-octave Hann wavelets in the FFT domain sparsified at
1 %, one windowless STFT per octave, halving rate and hop between octaves, length scaling).

The only deliberate difference is the half-band decimator. librosa resamples with soxr
(`soxr_hq`); here a linear-phase Kaiser FIR (cutoff at the new Nyquist, ~100 dB stopband)
does the same job, so values differ slightly near the band edges. Parity against the
research implementation is measured by tools/crema_parity.py and pinned by a regression
fixture (tests/fixtures/hcqt_reference.npz).

The transform streams: input arrives in chunks, decimator and framer state is bounded, and
only frame-rate magnitudes (216 x 2 per 93 ms) are kept, so memory does not grow with the
raw audio length.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
C128 = npt.NDArray[np.complex128]

SAMPLE_RATE = 44100
HOP = 4096
FPS = SAMPLE_RATE / HOP
FMIN = 32.70319566257483  # C1
BINS_PER_OCTAVE = 36
N_OCTAVES = 6
N_BINS = N_OCTAVES * BINS_PER_OCTAVE
HARMONICS = (1, 2)
AMIN = 1e-5
TOP_DB = 80.0
SPARSITY = 0.01
HANN_BANDWIDTH = 1.50018310546875  # librosa WINDOW_BANDWIDTHS["hann"]

# Half-band decimator: Kaiser-windowed sinc, cutoff at the new Nyquist, unity DC gain.
_FIR_TAPS = 129
_FIR_BETA = 10.06  # ~100 dB stopband (Kaiser's formula for A = 100)


def _decimation_filter() -> F64:
    n = np.arange(_FIR_TAPS) - (_FIR_TAPS - 1) / 2
    h = 0.5 * np.sinc(0.5 * n) * np.kaiser(_FIR_TAPS, _FIR_BETA)
    out: F64 = h / h.sum()
    return out


def relative_bandwidth(freqs: F64) -> F64:
    """librosa.filters._relative_bandwidth."""
    logf = np.log2(freqs)
    bpo = np.empty_like(freqs)
    bpo[0] = 1 / (logf[1] - logf[0])
    bpo[-1] = 1 / (logf[-1] - logf[-2])
    bpo[1:-1] = 2 / (logf[2:] - logf[:-2])
    out: F64 = (2.0 ** (2 / bpo) - 1) / (2.0 ** (2 / bpo) + 1)
    return out


def wavelet_lengths(freqs: F64, sr: float, alpha: F64) -> tuple[F64, float]:
    """librosa.filters.wavelet_lengths for a Hann window, filter_scale 1 and gamma 0."""
    q = 1.0 / alpha
    cutoff = float(np.max(freqs * (1 + 0.5 * HANN_BANDWIDTH / q)))
    out: F64 = q * sr / freqs
    return out, cutoff


def _sparsify_rows(x: C128, quantile: float) -> C128:
    """librosa.util.sparsify_rows: drop each row's smallest magnitudes summing to `quantile`."""
    mags = np.abs(x)
    norms = np.sum(mags, axis=1, keepdims=True)
    mag_sort = np.sort(mags, axis=1)
    cumulative = np.cumsum(mag_sort / norms, axis=1)
    threshold_idx = np.argmin(cumulative < quantile, axis=1)
    out = np.zeros_like(x)
    for i, j in enumerate(threshold_idx):
        keep = mags[i] >= mag_sort[i, j]
        out[i, keep] = x[i, keep]
    return out


def octave_basis(freqs: F64, alpha: F64, sr: float) -> tuple[C128, int]:
    """FFT-domain wavelet basis of one octave (librosa __vqt_filter_fft, norm 1)."""
    lengths, _ = wavelet_lengths(freqs, sr, alpha)
    filters = []
    for length, freq in zip(lengths, freqs, strict=True):
        n = np.arange(-length // 2, length // 2, dtype=float)
        sig = np.exp(1j * n * 2 * np.pi * freq / sr)
        sig *= np.hanning(len(sig) + 1)[:-1]  # periodic Hann (scipy get_window, fftbins)
        sig /= np.sum(np.abs(sig))
        filters.append(sig)
    n_fft = int(2.0 ** np.ceil(np.log2(np.max(lengths))))
    basis = np.zeros((len(freqs), n_fft), np.complex128)
    for i, sig in enumerate(filters):
        lpad = (n_fft - len(sig)) // 2
        basis[i, lpad : lpad + len(sig)] = sig
    basis *= lengths[:, None] / float(n_fft)
    fft_basis = np.fft.fft(basis, n=n_fft, axis=1)[:, : n_fft // 2 + 1]
    return _sparsify_rows(fft_basis, SPARSITY), n_fft


def _num_two_factors(x: int) -> int:
    n = 0
    while x > 0 and x % 2 == 0:
        n += 1
        x //= 2
    return n


def early_downsample_count(cutoff: float) -> int:
    """librosa __early_downsample_count for this transform's rate, hop and octaves."""
    nyquist = SAMPLE_RATE / 2.0
    count1 = max(0, int(np.ceil(np.log2(nyquist / cutoff)) - 1) - 1)
    count2 = max(0, _num_two_factors(HOP) - N_OCTAVES + 1)
    return min(count1, count2)


class _Plan:
    """Per stage (rate SAMPLE_RATE / 2**s): the rows of every harmonic's octave basis that are
    computed there, with all of librosa's scale factors folded into the rows."""

    def __init__(self) -> None:
        self.stage_rows: dict[int, list[tuple[int, slice, C128]]] = {}
        self.n_fft: dict[int, int] = {}
        self.max_stage = 0
        for h_index, h in enumerate(HARMONICS):
            freqs = FMIN * h * 2.0 ** (np.arange(N_BINS) / BINS_PER_OCTAVE)
            alpha = relative_bandwidth(freqs)
            _, cutoff = wavelet_lengths(freqs, SAMPLE_RATE, alpha)
            early = early_downsample_count(cutoff)
            sr_e = SAMPLE_RATE / 2**early
            lengths_e, _ = wavelet_lengths(freqs, sr_e, alpha)
            for octave in range(N_OCTAVES):
                stage = early + octave
                rate = SAMPLE_RATE / 2**stage
                hi = N_BINS - BINS_PER_OCTAVE * octave
                sl = slice(hi - BINS_PER_OCTAVE, hi)
                basis, n_fft = octave_basis(freqs[sl], alpha[sl], rate)
                # resample(scale=True) multiplies by sqrt(2) per halving from 44.1 kHz; vqt
                # rescales each octave by sqrt(sr_e / rate) and finally divides by
                # sqrt(length at sr_e).
                factor = math.sqrt(2.0) ** stage * math.sqrt(sr_e / rate)
                basis = basis * (factor / np.sqrt(lengths_e[sl]))[:, None]
                if self.n_fft.setdefault(stage, n_fft) != n_fft:
                    raise AssertionError("one FFT size per stage expected")
                self.stage_rows.setdefault(stage, []).append((h_index, sl, basis))
                self.max_stage = max(self.max_stage, stage)
        self.first_stage = min(self.stage_rows)


_PLAN: _Plan | None = None


def plan() -> _Plan:
    global _PLAN
    if _PLAN is None:
        _PLAN = _Plan()
    return _PLAN


def _fast_size(n: int) -> int:
    """Smallest 5-smooth integer >= n (fast for pocketfft)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


class _Decimator:
    """Streaming zero-phase FIR lowpass + keep every second sample (output k = time 2k)."""

    def __init__(self, fir: F64) -> None:
        self._h = fir
        self._spectra: dict[int, C128] = {}
        self._m = (len(fir) - 1) // 2
        self._buf = np.zeros(self._m, np.float64)  # zero history before the signal
        self._base = -self._m  # input index of _buf[0]
        self._next = 0  # next output index
        self._total = 0

    def _emit(self, last: int) -> F64:
        if last < self._next:
            return np.zeros(0, np.float64)
        start = 2 * self._next - self._m
        stop = 2 * last + self._m + 1
        seg = self._buf[start - self._base : stop - self._base]
        # Circular convolution of length >= len(seg) only wraps into the first taps-1
        # outputs, which are discarded anyway.
        size = _fast_size(len(seg))
        spectrum = self._spectra.get(size)
        if spectrum is None:
            spectrum = self._spectra[size] = np.fft.rfft(self._h, size)
        full = np.fft.irfft(np.fft.rfft(seg, size) * spectrum, size)
        valid = full[len(self._h) - 1 : len(seg)]  # outputs centred on 2k for k in range
        out: F64 = valid[::2]
        drop = 2 * (last + 1) - self._m - self._base
        self._buf = self._buf[drop:]
        self._base += drop
        self._next = last + 1
        return out

    def push(self, x: F64) -> F64:
        self._total += len(x)
        self._buf = np.concatenate([self._buf, x])
        end = self._base + len(self._buf)  # exclusive input index available
        return self._emit((end - 1 - self._m) // 2)

    def finish(self) -> F64:
        self._buf = np.concatenate([self._buf, np.zeros(self._m + 2, np.float64)])
        return self._emit(-(-self._total // 2) - 1)


class _Framer:
    """Streaming centred STFT (window of ones, zero padding) projected onto basis rows."""

    def __init__(self, n_fft: int, hop: int, rows: list[tuple[int, slice, C128]]) -> None:
        self.n_fft, self.hop = n_fft, hop
        self._basis = np.concatenate([b for _, _, b in rows]).T.copy()  # (n_fft//2+1, k)
        self.rows = [(h, sl) for h, sl, _ in rows]
        self._buf = np.zeros(n_fft // 2, np.float64)
        self._total = 0
        self.count = 0
        self.out: list[F32] = []

    def _emit(self) -> None:
        count = 0 if len(self._buf) < self.n_fft else 1 + (len(self._buf) - self.n_fft) // self.hop
        if count == 0:
            return
        idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(count)[:, None]
        spec = np.fft.rfft(self._buf[idx], axis=1)
        self.out.append(np.abs(spec @ self._basis).astype(np.float32))
        self.count += count
        self._buf = self._buf[count * self.hop :]

    def push(self, x: F64) -> None:
        self._total += len(x)
        self._buf = np.concatenate([self._buf, x])
        self._emit()

    def finish(self) -> None:
        self._buf = np.concatenate([self._buf, np.zeros(self.n_fft // 2, np.float64)])
        self._emit()


class HCQTStream:
    """Push mono 44.1 kHz audio in chunks, then finish() -> (frames, 216, 2) float32 dB."""

    def __init__(self) -> None:
        p = plan()
        fir = _decimation_filter()
        self._decimators = [_Decimator(fir) for _ in range(p.max_stage)]
        self._framers = {
            s: _Framer(p.n_fft[s], HOP // 2**s, rows) for s, rows in p.stage_rows.items()
        }
        self._total = 0

    def _feed(self, stage: int, x: F64, final: bool) -> None:
        framer = self._framers.get(stage)
        if framer is not None:
            framer.push(x)
            if final:
                framer.finish()
        if stage < len(self._decimators):
            dec = self._decimators[stage]
            y = dec.push(x)
            if final:
                y = np.concatenate([y, dec.finish()])
            self._feed(stage + 1, y, final)

    def push(self, samples: F32) -> None:
        self._total += len(samples)
        self._feed(0, samples.astype(np.float64), final=False)

    def finish(self) -> F32:
        self._feed(0, np.zeros(0, np.float64), final=True)
        n_frames = self._total // HOP  # pumpp: floor(duration * sr / hop)
        # librosa trims each harmonic's octaves to the shortest, then fix_length pads/trims.
        usable = dict.fromkeys(range(len(HARMONICS)), n_frames)
        for framer in self._framers.values():
            for h, _ in framer.rows:
                usable[h] = min(usable[h], framer.count)
        # Blocks are written straight into the output (no full-length intermediate copies).
        out = np.zeros((n_frames, N_BINS, len(HARMONICS)), np.float32)
        for framer in self._framers.values():
            row = 0
            for block in framer.out:
                col = 0
                for h, sl in framer.rows:
                    width = sl.stop - sl.start
                    stop = min(row + len(block), usable[h])
                    if stop > row:
                        out[row:stop, sl, h] = block[: stop - row, col : col + width]
                    col += width
                row += len(block)
            framer.out.clear()
        for h in range(len(HARMONICS)):
            _to_db_inplace(out[:, :, h])
        return out


def _to_db_inplace(mag: F32) -> None:
    """librosa.amplitude_to_db(S, ref=np.max, amin=1e-5, top_db=80) on float32 magnitudes:
    10 log10(max(amin^2, S^2)) = 20 log10(max(amin, S)) for S >= 0."""
    if mag.size == 0:
        return
    ref = float(mag.max())
    np.maximum(mag, AMIN, out=mag)
    np.log10(mag, out=mag)
    mag *= 20.0
    mag -= 20.0 * math.log10(max(AMIN, ref))
    np.maximum(mag, mag.max() - TOP_DB, out=mag)


def hcqt(samples: F32, chunk: int = 65536) -> F32:
    """Convenience: the whole transform of an in-memory signal, streamed in chunks."""
    s = HCQTStream()
    for i in range(0, len(samples), chunk):
        s.push(samples[i : i + chunk])
    return s.finish()
