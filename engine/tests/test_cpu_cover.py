"""Exercise the worker boundary without loading a generative model."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from xsample.generation import job, runtime


@pytest.mark.parametrize("task", ["music", "vocals"])
def test_cpu_audio_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    python = tmp_path / ".venv/Scripts/python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("XSAMPLE_ACE_CPU_HOME", str(tmp_path))
    source = tmp_path / "sample.wav"
    sf.write(source, np.zeros((48000 * 6, 2)), 48000)
    stem = task == "vocals"
    name = "cpu-vocals" if stem else "cpu-cover"
    spec = tmp_path / f"{name}.json"

    def fake(argv: list[str | Path], **kw: Any) -> None:
        req = json.loads(spec.read_text(encoding="utf8"))
        if stem:
            assert argv[-1] == "vocals"
            assert sf.info(req["src_audio"]).frames == 4 * 48000
            assert req["lyrics"] == "Words"
            assert "Instrumental intro" not in req["caption"]
        else:
            assert req["lyrics"] == "[Intro]\nWords\n[Outro]"
            assert req["audio_cover_strength"] == 0.6
            assert req["task_type"] == "cover-nofsq"
        sf.write(tmp_path / f"{name}.wav", np.full((48000, 2), 0.1), 48000)

    monkeypatch.setattr(job, "run_child", fake)
    params = {
        "seed": 711,
        "task": task,
        "lyrics": "Words",
        "duration_s": 6.0,
        "cpu_cover": True,
        "song_window": {"start_s": 1, "end_s": 5, "duration_s": 6, "evidence": "test"},
    }
    wav, device, _ = job._run_acestep(
        params,
        runtime.Paths(tmp_path),
        tmp_path,
        source if stem else None,
        None if stem else source,
        0.8,
        "cpu",
        {},
        [],
        lambda *_: None,
        lambda: False,
        lambda: None,
    )
    assert device == "cpu" and not spec.exists()
    if stem:
        data, _ = sf.read(wav)
        assert not data[:48000].any() and data[48000:].any()
