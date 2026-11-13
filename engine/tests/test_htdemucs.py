"""HTDemucs research separator: the NumPy signal chain, the license gate, and (with
`-m research`, when the export is installed) parity with PyTorch and the real worker.

The research tests use the model in the local model store; nothing is downloaded."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_separation_job import make_project, params, staging_entries
from xsample.api.app import EngineState
from xsample.jobs import kinds
from xsample.jobs.manager import JobManager
from xsample.separation import htdemucs, metrics
from xsample.separation.builtin import default_registry
from xsample.separation.registry import LicenseBlocked, UnknownModel, purpose_blockers
from xsample.separation.rights import LicenseEvidence

SR = htdemucs.SAMPLE_RATE


# --- no model needed ------------------------------------------------------------------------


# Upstream's inverse (HTDemucs._ispec) feeds two zero frames at each end, so the first and
# last EDGE samples of a segment come back attenuated. The network was trained with that, and
# the engine's overlap-add gives segment edges almost no weight; it is reproduced, not fixed.
EDGE = htdemucs.HOP // 2 * 3


@pytest.mark.parametrize("length", [htdemucs.HOP * 8, htdemucs.HOP * 8 + 333, 5000])
def test_inverse_spectrogram_undoes_spectrogram_away_from_the_edges(length: int) -> None:
    tone = np.sin(2 * np.pi * 440 * np.arange(length) / SR)[None] * np.ones((2, 1))
    z = htdemucs.spectrogram(tone)
    assert z.shape == (2, htdemucs.NFFT // 2, -(-length // htdemucs.HOP))
    back = htdemucs.inverse_spectrogram(z, length)
    assert back.shape == tone.shape
    assert metrics.sdr(tone[:, EDGE:-EDGE], back[:, EDGE:-EDGE]) > 100.0
    assert 5.0 < metrics.sdr(tone[:, :EDGE], back[:, :EDGE]) < 30.0  # the documented edge loss


def test_network_layout_round_trip() -> None:
    length = htdemucs.HOP * 6
    t = np.arange(length) / SR
    x = np.stack([np.sin(2 * np.pi * 330 * t), 0.5 * np.sin(2 * np.pi * 1000 * t)])
    mag = htdemucs.magnitude(htdemucs.spectrogram(x))
    assert mag.shape == (4, htdemucs.NFFT // 2, 6) and mag.dtype == np.float32
    # Four "stems" whose spectrogram branch is the mix and whose waveform branch is zero.
    spec = np.repeat(mag[None], 4, axis=0)
    stems = htdemucs.combine(spec, np.zeros((4, 2, length), np.float32), length)
    assert stems.shape == (4, 2, length) and stems.dtype == np.float32
    assert metrics.sdr(x[:, EDGE:-EDGE].astype(np.float32), stems[2][:, EDGE:-EDGE]) > 60.0


def test_the_license_allows_research_evaluation_and_nothing_else() -> None:
    info = htdemucs.info()
    assert info.license.clearance.value == "unresolved"
    assert purpose_blockers(info, "research_eval") == []
    assert purpose_blockers(info, "local_edit")
    publishing = purpose_blockers(info, "publishing")
    assert {"weights_license is not confirmed", "training_data is not confirmed"} <= set(publishing)
    assert info.test_double is False and info.stems == ("drums", "bass", "other", "vocals")


def test_the_model_exists_only_when_research_models_are_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(htdemucs.RESEARCH_ENV, raising=False)
    with pytest.raises(UnknownModel):
        default_registry().info(htdemucs.MODEL_ID)
    assert [i.id for i in default_registry().listing()] == []
    monkeypatch.setenv(htdemucs.RESEARCH_ENV, "1")
    registry = default_registry()
    assert registry.info(htdemucs.MODEL_ID).identity == htdemucs.identity()
    with pytest.raises(LicenseBlocked):
        registry.open(htdemucs.MODEL_ID, "local_edit")
    with pytest.raises(LicenseBlocked):
        registry.open(htdemucs.MODEL_ID, "publishing")


def test_only_the_pinned_file_is_loaded(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not installed"):
        htdemucs.load_verified(tmp_path)
    path = htdemucs.model_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the model")
    with pytest.raises(ValueError, match="pinned"):
        htdemucs.load_verified(tmp_path)


# --- research: the installed export ----------------------------------------------------------

research = pytest.mark.research


def music(seconds: float, seed: int = 3) -> np.ndarray:
    """(frames, 2) test audio: tones, a bass note and noise bursts."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(seconds * SR)) / SR
    burst = rng.standard_normal(t.size) * np.exp(-((t * 2) % 1.0) * 30) * 0.3
    left = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 55 * t) + burst
    right = 0.2 * np.sin(2 * np.pi * 277.2 * t) + 0.25 * np.sin(2 * np.pi * 55 * t) + 0.8 * burst
    return np.stack([left, right], axis=1).astype(np.float32)


def research_params(root: Path, media: str, frames: int, **over: Any) -> dict[str, Any]:
    base = params(root, media, frames, model_id=htdemucs.MODEL_ID, purpose="research_eval")
    base["allow_test_double"] = False
    base.update(over)
    return base


@pytest.fixture
def research_env(monkeypatch: pytest.MonkeyPatch) -> None:
    if not htdemucs.model_path().is_file():
        pytest.skip("the HTDemucs research export is not installed")
    monkeypatch.setenv(htdemucs.RESEARCH_ENV, "1")  # inherited by the worker


@research
def test_cpu_output_matches_pytorch_and_is_deterministic(research_env: None) -> None:
    with np.load(htdemucs.model_path().with_name("reference.npz")) as ref:
        mix, stems = ref["mix"], ref["stems"]
    separator = htdemucs.HTDemucsSeparator("cpu")
    first = separator.separate(mix)
    second = separator.separate(mix)
    for i, name in enumerate(htdemucs.SOURCES):
        assert metrics.sdr(stems[i], first[name]) >= 40.0, name
        assert np.array_equal(first[name], second[name]), name


@research
def test_a_research_job_runs_in_the_worker_and_its_stems_cannot_be_published(
    research_env: None, tmp_path: Path, settings: Any
) -> None:
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    try:
        audio = music(12.0)
        media = make_project(tmp_path, audio)
        job = manager.submit("separate_audio", research_params(tmp_path, media, len(audio)))
        final = manager.wait(job.id, timeout=600)
        assert final["state"] == "succeeded", final["error"]
        result = final["result"]
        assert result["genuine_separation"] is True
        assert [s["stem"] for s in result["stems"]] == list(htdemucs.SOURCES)
        assert all(s["frames"] == len(audio) for s in result["stems"])
        assert result["model"]["license_clearance"] == "unresolved"
        assert result["model"]["backend_report"] == {"requested": "cpu", "used": "cpu"}
        for stem in result["stems"]:
            # The license snapshot travels with every stem and keeps it unpublishable.
            saved = LicenseEvidence.from_json(stem["provenance"]["license"])
            assert saved.owner_waivers == ("research_eval",)
            assert saved.blockers("publishing") and saved.blockers("local_edit")
        assert final["peak_worker_memory_bytes"] < settings.worker_memory_limit_bytes
        print("cpu worker peak MiB", final["peak_worker_memory_bytes"] >> 20)

        # The same model is refused for editing and for publishing, in the worker too.
        for purpose in ("local_edit", "publishing"):
            p = research_params(tmp_path, media, len(audio), purpose=purpose)
            refused = manager.wait(manager.submit("separate_audio", p).id, timeout=120)
            assert refused["state"] == "failed" and purpose in refused["error"]
    finally:
        manager.shutdown()


@research
def test_cancel_then_timeout_then_a_clean_run(
    research_env: None, tmp_path: Path, settings: Any
) -> None:
    # One CPU segment takes about 2.5 s and cancellation is checked between segments, so the
    # grace period must cover a segment for the worker to stop by itself.
    settings = dataclasses.replace(settings, cancel_grace_s=6.0)
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    original = kinds.KINDS["separate_audio"]
    try:
        audio = music(60.0)
        media = make_project(tmp_path, audio)

        job = manager.submit("separate_audio", research_params(tmp_path, media, len(audio)))
        deadline = time.monotonic() + 300
        while manager.get(job.id)["progress"] < 0.2 and time.monotonic() < deadline:
            time.sleep(0.05)
        asked = time.monotonic()
        manager.cancel(job.id)
        final = manager.wait(job.id, timeout=120)
        print(f"cancel honoured in {time.monotonic() - asked:.1f} s", final["forced_termination"])
        assert final["state"] == "cancelled" and final["result"] is None
        assert final["forced_termination"] is False, "the worker stopped at a segment boundary"
        assert 0.2 <= final["progress"] < 1.0
        assert staging_entries(tmp_path) == []

        kinds.KINDS["separate_audio"] = dataclasses.replace(original, timeout_s=lambda _p: 8.0)
        p = research_params(tmp_path, media, len(audio))
        timed_out = manager.wait(manager.submit("separate_audio", p).id, timeout=120)
        kinds.KINDS["separate_audio"] = original
        assert timed_out["state"] == "failed" and "timed out" in timed_out["error"]
        assert timed_out["forced_termination"] is True
        assert staging_entries(tmp_path) == []

        short = music(9.0)
        media2 = make_project(tmp_path, short, name="short.wav")
        p = research_params(tmp_path, media2, len(short))
        again = manager.wait(manager.submit("separate_audio", p).id, timeout=600)
        assert again["state"] == "succeeded", again["error"]
    finally:
        kinds.KINDS["separate_audio"] = original
        manager.shutdown()


@research
@pytest.mark.gpu
def test_directml_is_used_only_after_it_verified_against_cpu(
    research_env: None, tmp_path: Path, settings: Any
) -> None:
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    try:
        audio = music(40.0)
        media = make_project(tmp_path, audio)
        p = research_params(tmp_path, media, len(audio), backend="directml")
        final = manager.wait(manager.submit("separate_audio", p).id, timeout=600)
        assert final["state"] == "succeeded", final["error"]
        model = final["result"]["model"]
        report = model["backend_report"]
        print("directml worker peak MiB", final["peak_worker_memory_bytes"] >> 20, report)
        assert report["requested"] == "directml"
        # Either outcome is honest; what must hold is that the two agree with each other.
        if report["used"] == "directml":
            assert model["backend"] == "directml"
            assert report["parity_db"] >= htdemucs.PARITY_DB
            assert report["nodes_outside_directml"] == [] and report["kernel_events"] > 0
        else:
            assert model["backend"] == "cpu" and report["reason"]
        assert final["peak_worker_memory_bytes"] < settings.worker_memory_limit_bytes
    finally:
        manager.shutdown()
