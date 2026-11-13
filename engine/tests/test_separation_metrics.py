"""SDR, SI-SDR, windowed medians and lag on signals whose answers are known in closed form."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xsample.separation import metrics

SR = 16000


def tone(freq: float, seconds: float = 2.0, channels: int = 2) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    return np.tile(np.sin(2 * np.pi * freq * t).astype(np.float32), (channels, 1))


def test_sdr_matches_a_known_noise_level() -> None:
    rng = np.random.default_rng(0)
    s = tone(220.0)
    noise = rng.standard_normal(s.shape).astype(np.float32)
    noise *= np.sqrt(np.sum(s**2) / np.sum(noise**2)) * 10 ** (-20 / 20)  # exactly 20 dB below
    assert metrics.sdr(s, s + noise) == pytest.approx(20.0, abs=1e-3)
    assert metrics.sdr(s, s) == math.inf
    assert metrics.sdr(s, np.zeros_like(s)) == pytest.approx(0.0, abs=1e-9)
    assert math.isnan(metrics.sdr(np.zeros_like(s), s))


def test_si_sdr_ignores_gain_and_offset_but_sdr_does_not() -> None:
    rng = np.random.default_rng(1)
    s = tone(330.0)
    noisy = s + 0.01 * rng.standard_normal(s.shape).astype(np.float32)
    base = metrics.si_sdr(s, noisy)
    assert metrics.si_sdr(s, 0.25 * noisy + 0.1) == pytest.approx(base, abs=1e-3)
    assert metrics.sdr(s, 0.25 * noisy) < 3.0 < base
    # An orthogonal estimate carries none of the reference.
    assert metrics.si_sdr(tone(200.0), tone(300.0)) < -40.0


def test_shapes_must_match_and_signals_must_exist() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        metrics.sdr(tone(100.0), tone(100.0, seconds=1.0))
    with pytest.raises(ValueError, match="empty"):
        metrics.si_sdr(np.zeros((2, 0), np.float32), np.zeros((2, 0), np.float32))


def test_windowed_median_skips_silent_reference_windows_and_resists_one_bad_window() -> None:
    rng = np.random.default_rng(2)
    s = tone(440.0, seconds=6.0)
    s[:, 2 * SR : 4 * SR] = 0.0  # two silent seconds
    estimate = s + 0.001 * rng.standard_normal(s.shape).astype(np.float32)
    estimate[:, :SR] = 0.0  # the first second is lost entirely
    median, used, skipped = metrics.windowed_median(metrics.sdr, s, estimate, SR)
    assert (used, skipped) == (4, 2)
    assert median > 50.0  # the lost second does not drag the median down
    assert metrics.sdr(s, estimate) < 7.0  # but it dominates the whole-track value
    silent = np.zeros_like(s)
    assert math.isnan(metrics.windowed_median(metrics.sdr, silent, estimate, SR)[0])


@pytest.mark.parametrize("delay", [0, 1, 37, -5])
def test_best_lag_finds_the_delay_of_the_estimate(delay: int) -> None:
    rng = np.random.default_rng(3)
    s = rng.standard_normal((2, SR)).astype(np.float32)
    e = np.roll(s, delay, axis=-1)
    if delay > 0:
        e[:, :delay] = 0.0
    elif delay < 0:
        e[:, delay:] = 0.0
    assert metrics.best_lag(s, 0.5 * e, max_lag=800) == delay


def test_best_lag_is_bounded_and_zero_for_silence() -> None:
    rng = np.random.default_rng(4)
    s = rng.standard_normal((1, 4000)).astype(np.float32)
    far = np.roll(s, 300, axis=-1)
    assert abs(metrics.best_lag(s, far, max_lag=50)) <= 50
    assert metrics.best_lag(s, np.zeros_like(s), max_lag=50) == 0
    with pytest.raises(ValueError, match="negative"):
        metrics.best_lag(s, s, max_lag=-1)
