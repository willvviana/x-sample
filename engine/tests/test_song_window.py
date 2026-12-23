from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from xsample.audio import transcript
from xsample.generation import song_window, vocals


def test_edges_and_tags() -> None:
    result = SimpleNamespace(
        sample_rate=100,
        frames=5100,
        rhythm=SimpleNamespace(downbeats=list(range(0, 5000, 200))),
        structure=SimpleNamespace(
            loudness_curve=[
                SimpleNamespace(position=i * 100, db=-20 if 3 <= i <= 49 else -64)
                for i in range(51)
            ]
        ),
    )
    plan = song_window.estimate(result)
    assert plan and (plan.start_s, plan.end_s) == (6, 46)
    text, direction = song_window.guide("[Intro]\n[Verse]\nWords", plan)
    assert text.count("[Intro]") == 1 and text.endswith("[Outro]") and "46s" in direction
    assert song_window.estimate(result, 10) is None
    result.rhythm.downbeats = []
    assert song_window.estimate(result) is None


def test_stem_silent_outside_window(tmp_path: Path) -> None:
    rate = 16000
    signal = np.random.default_rng(21).normal(0, 0.02, (6 * rate, 2))
    raw = tmp_path / "test.wav"
    sf.write(raw, signal, rate)
    path = vocals.gate_and_level(raw, raw, tmp_path / "out.wav", [(1, 5)], -1.5, strict_edges=True)
    data, _ = sf.read(path)
    assert not data[:rate].any() and not data[5 * rate :].any()
    assert data[2 * rate : 3 * rate].any()


def test_missing_transcriber(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        transcript.transcribe(tmp_path, tmp_path / "none", 5, "pt", lambda *_: None, lambda: None)
