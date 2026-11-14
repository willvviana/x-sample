"""Research-only separation outputs stay out of projects, and the research tool refuses input
it cannot use. With `-m research` (model installed) the tool runs end to end in a worker."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from tests.test_jobs import wait_for_state
from xsample.audio import media
from xsample.audio.errors import AudioError
from xsample.jobs import kinds
from xsample.project import layout
from xsample.separation import htdemucs, research
from xsample.separation.builtin import MID_SIDE_ID

SR = htdemucs.SAMPLE_RATE
TOOL = Path(__file__).resolve().parents[1] / "tools" / "research_separation.py"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "data"
    monkeypatch.setattr(research, "default_data_dir", lambda: target)
    return target


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("research_separation", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tone(path: Path, seconds: float = 1.0, rate: int = SR, hz: float = 220.0) -> Path:
    t = np.arange(round(seconds * rate)) / rate
    wave = (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    sf.write(path, np.stack([wave, wave], axis=1), rate, subtype="FLOAT")
    return path


def do_import(project: Path, src: Path) -> dict[str, Any]:
    layout.ensure_layout(project)
    incoming = project / layout.INCOMING / src.name
    incoming.write_bytes(src.read_bytes())
    return media.import_audio(
        str(project), str(incoming), src.name, SR, "keep", "import", None,
        lambda _f, _m: None, lambda: False,
    )  # fmt: skip


def test_the_ledger_finds_recorded_files_and_survives_a_damaged_line(
    data_dir: Path, tmp_path: Path
) -> None:
    stem = tone(tmp_path / "research-only.drums.wav")
    assert research.lookup(research.file_sha256(stem)) is None  # no ledger yet
    entries = research.record_outputs([stem], model_identity="m:1", run="r1")
    with research.ledger_path().open("a", encoding="utf-8") as handle:
        handle.write("not json\n")
    other = tone(tmp_path / "research-only.bass.wav", hz=55.0)
    research.record_outputs([other], model_identity="m:1", run="r2")

    assert research.ledger_path() == data_dir / "research" / "ledger.jsonl"
    assert research.lookup(entries[0]["sha256"]) == entries[0]
    found = research.lookup(research.file_sha256(other))
    assert found is not None and found["run"] == "r2"
    assert research.lookup("0" * 64) is None


def test_a_research_stem_cannot_be_imported_into_a_project(data_dir: Path, tmp_path: Path) -> None:
    stem = tone(tmp_path / "research-only.drums.wav")
    plain = tone(tmp_path / "mine.wav", hz=330.0)
    research.record_outputs([stem], model_identity="htdemucs-research:abc", run="r1")
    project = tmp_path / "project"

    with pytest.raises(AudioError, match="research-only separation output"):
        do_import(project, stem)
    # Nothing of it stays behind: no upload, no stored original, no working copy.
    for sub in (layout.SOURCES, layout.INCOMING, layout.MEDIA):
        assert not list((project / sub).iterdir()), sub
    assert do_import(project, plain)["source"]["original_name"] == "mine.wav"


def test_the_tool_refuses_other_rates_unless_resampling_is_asked_for(
    tool: ModuleType, tmp_path: Path
) -> None:
    src = tone(tmp_path / "in48.wav", rate=48000)
    with pytest.raises(tool.Refused, match="--resample"):
        tool.to_working_copy(src, tmp_path / "a" / "mix.wav", False)
    done = tool.to_working_copy(src, tmp_path / "b" / "mix.wav", True)
    assert done["resampled"] is True and done["sample_rate"] == 48000
    assert sf.info(tmp_path / "b" / "mix.wav").samplerate == SR
    assert done["working_frames"] == SR  # one second, at the model's rate

    same = tool.to_working_copy(tone(tmp_path / "in44.wav"), tmp_path / "c" / "mix.wav", False)
    assert same["resampled"] is False and same["working_frames"] == SR
    with pytest.raises(tool.Refused, match="STEM=FILE"):
        tool.parse_refs(["guitar=x.wav"])


def test_reference_scores_have_known_answers(tool: ModuleType, tmp_path: Path) -> None:
    t = np.arange(SR * 2) / SR
    drums = np.stack([np.sin(2 * np.pi * 180 * t)] * 2).astype(np.float32) * 0.3
    bass = np.stack([np.sin(2 * np.pi * 55 * t)] * 2).astype(np.float32) * 0.3
    mix = drums + bass
    files = {}
    for name, est in (("drums", drums * 0.999), ("bass", np.roll(bass, 3, axis=1))):
        files[name] = tmp_path / f"{name}.wav"
        sf.write(files[name], est.T, SR, subtype="FLOAT")
    scored = tool.score({"drums": drums, "bass": bass}, files, mix)

    assert scored["stems"]["drums"]["sdr_db"] == 60.0  # a 0.1 % gain error
    assert scored["stems"]["drums"]["lag_samples"] == 0
    assert scored["stems"]["bass"]["lag_samples"] == 3  # the estimate is three samples late
    assert scored["stems"]["drums"]["leakage_db"]["bass"] < -60  # orthogonal tones
    assert scored["references_sum_vs_mix_db"] < -100
    assert scored["references_cover_all_stems"] is False
    described = tool.describe(mix, files)
    assert described["stems"]["drums"]["length_equals_input"] is True
    assert "no separation accuracy" in described["meaning"]


def test_a_kind_can_extend_the_grace_period_before_a_forced_kill(
    manager_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    spec = dataclasses.replace(kinds.KINDS["test.hang"], cancel_latency_s=lambda _p: 2.0)
    monkeypatch.setitem(kinds.KINDS, "test.hang", spec)
    manager = manager_factory(cancel_grace_s=0.5)
    job = manager.submit("test.hang")
    wait_for_state(manager, job.id, {"running"})
    asked = time.monotonic()
    manager.cancel(job.id)
    final = manager.wait(job.id, timeout=30)
    waited = time.monotonic() - asked
    assert final["state"] == "cancelled" and final["forced_termination"] is True
    assert 2.5 <= waited < 6.0, waited  # grace 0.5 s plus the kind's 2 s, not 0.5 s


def test_only_the_research_model_declares_a_cancel_latency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def params(model_id: str) -> kinds.SeparateParams:
        return kinds.SeparateParams(
            project_dir=str(tmp_path), run_id="0" * 32, source_id="src_" + "0" * 12,
            media_path="cache/media/m.wav", media_sha256="0" * 64, sample_rate=SR, frames=10,
            model_id=model_id,
        )  # fmt: skip

    latency = kinds.KINDS["separate_audio"].cancel_latency_s
    assert latency is not None
    monkeypatch.setenv(htdemucs.RESEARCH_ENV, "1")
    assert latency(params(htdemucs.MODEL_ID)) == htdemucs.CANCEL_LATENCY_S == 12.0
    assert latency(params(MID_SIDE_ID)) == 0.0
    monkeypatch.delenv(htdemucs.RESEARCH_ENV)
    assert latency(params(htdemucs.MODEL_ID)) == 0.0  # not registered: the worker rejects it


@pytest.mark.research
def test_the_tool_separates_scores_and_registers_its_outputs(
    tool: ModuleType, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not htdemucs.model_path().is_file():
        pytest.skip("the HTDemucs research export is not installed")
    monkeypatch.setenv(htdemucs.RESEARCH_ENV, "1")
    t = np.arange(SR * 9) / SR
    rng = np.random.default_rng(5)
    drums = 0.4 * rng.standard_normal(t.size) * np.exp(-((t * 2) % 1.0) * 30)
    bass = 0.3 * np.sin(2 * np.pi * 55 * t)
    for name, wave in (("drums", drums), ("bass", bass), ("mix", drums + bass)):
        sf.write(tmp_path / f"{name}.wav", np.stack([wave, wave], 1).astype(np.float32), SR,
                 subtype="FLOAT")  # fmt: skip
    args = tool.argparse.Namespace(
        mix=str(tmp_path / "mix.wav"), name="unit run", backend="cpu", resample=False,
        ref=[f"drums={tmp_path / 'drums.wav'}", f"bass={tmp_path / 'bass.wav'}"],
        out_root=str(tmp_path / "runs"),
    )  # fmt: skip
    assert tool.cmd_run(args) == 0

    (run,) = (tmp_path / "runs").iterdir()
    report = json.loads((run / "report.json").read_text("utf-8"))
    assert report["mode"] == "mix plus reference stems"
    assert report["model"]["purpose"] == "research_eval"
    assert report["model"]["license"]["clearance"] == "unresolved"
    assert report["performance"]["worker_peak_memory_mib_job_object"] > 100
    scored = report["against_references"]["stems"]
    assert set(scored) == {"drums", "bass"} and scored["bass"]["sdr_db"] is not None
    stems = sorted(p.name for p in (run / "stems").iterdir())
    assert stems == [f"research-only.{s}.wav" for s in sorted(htdemucs.SOURCES)]
    for path in (run / "stems").iterdir():
        assert research.lookup(research.file_sha256(path)) is not None
    assert (run / "listen.html").is_file() and (run / "RESEARCH_ONLY.txt").is_file()
    # The folder is not a project and holds no leftovers from the job.
    assert not (run / "project.json").exists()
    assert not list((run / layout.TMP).rglob("*.wav"))
