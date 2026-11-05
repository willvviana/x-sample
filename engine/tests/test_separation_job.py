"""The `separate_audio` job: in-process behaviour and real worker processes.

Only weight-free test doubles are used. They split stereo into centre and sides, which is
exactly checkable, and they are refused unless a test says otherwise.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import subprocess
import time
import tracemalloc
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from xsample.api.app import EngineState
from xsample.audio.errors import AudioError
from xsample.jobs import kinds
from xsample.jobs.manager import JobManager, JobRejectedError
from xsample.project import layout
from xsample.separation import job as sep_job
from xsample.separation.builtin import (
    BAD_SHAPE_ID,
    CRASH_ID,
    MID_SIDE_ID,
    NAN_ID,
    SLOW_ID,
    default_registry,
)
from xsample.separation.engine import Cancelled
from xsample.separation.provenance import StemProvenance, publishing_blockers
from xsample.separation.registry import SeparatorRegistry

RATE = 44100
PCM_SHA = "ab" * 32
SOURCE_ID = "src_0123456789ab"


def make_project(root: Path, audio: np.ndarray, rate: int = RATE, name: str = "m.wav") -> str:
    """Writes a media working copy and returns its project-relative path."""
    layout.ensure_layout(root)
    path = root / layout.MEDIA / name
    sf.write(path, audio, rate, subtype="FLOAT")
    return f"{layout.MEDIA}/{name}"


def noise(frames: int, channels: int = 2, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((frames, channels)) * 0.1).astype(np.float32)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def params(root: Path, media: str, frames: int, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "project_dir": str(root),
        "run_id": uuid.uuid4().hex,
        "source_id": SOURCE_ID,
        "media_path": media,
        "media_sha256": PCM_SHA,
        "sample_rate": RATE,
        "frames": frames,
        "model_id": MID_SIDE_ID,
        "allow_test_double": True,
    }
    base.update(over)
    return base


def run_inline(
    p: dict[str, Any], cancelled: Any = None, registry: Any = None, progress: Any = None
) -> dict[str, Any]:
    return sep_job.run_separation(
        project_dir=p["project_dir"],
        run_id=p["run_id"],
        source_id=p["source_id"],
        media_path=p["media_path"],
        media_sha256=p["media_sha256"],
        sample_rate=p["sample_rate"],
        frames=p["frames"],
        model_id=p["model_id"],
        purpose=p.get("purpose", "local_edit"),
        backend=p.get("backend", "cpu"),
        overlap=p.get("overlap"),
        allow_test_double=p.get("allow_test_double", False),
        progress=progress or (lambda f, m: None),
        cancelled=cancelled or (lambda: False),
        registry=registry,
    )


def staging_entries(root: Path) -> list[str]:
    base = root / sep_job.STAGING
    return sorted(c.name for c in base.iterdir()) if base.exists() else []


# --- in-process: correctness ----------------------------------------------------------


def test_stems_have_the_right_geometry_and_sum_to_the_input(tmp_path: Path) -> None:
    audio = noise(30_000)
    media = make_project(tmp_path, audio)
    result = run_inline(params(tmp_path, media, 30_000))

    assert [s["stem"] for s in result["stems"]] == ["center", "sides"]
    total = np.zeros_like(audio)
    for s in result["stems"]:
        path = tmp_path / s["path"]
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        assert rate == s["sample_rate"] == RATE
        assert data.shape == (30_000, 2) and s["channels"] == 2 and s["frames"] == 30_000
        assert s["duration_s"] == pytest.approx(30_000 / RATE)
        assert s["sha256"] == file_sha(path) and s["bytes"] == path.stat().st_size
        assert (
            s["pcm_sha256"]
            == hashlib.sha256(sf.read(path, dtype="float32")[0].tobytes()).hexdigest()
        )
        total += data
    assert np.max(np.abs(total - audio)) < 1e-5
    center = sf.read(tmp_path / result["stems"][0]["path"], dtype="float32", always_2d=True)[0]
    expected = np.repeat(audio.mean(axis=1, keepdims=True), 2, axis=1)
    assert np.max(np.abs(center - expected)) < 1e-5


def test_original_audio_is_never_modified(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(20_000))
    path = tmp_path / media
    before, mtime = file_sha(path), path.stat().st_mtime_ns
    run_inline(params(tmp_path, media, 20_000))
    assert file_sha(path) == before and path.stat().st_mtime_ns == mtime


def test_provenance_records_model_parent_and_license(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(10_000))
    result = run_inline(params(tmp_path, media, 10_000))
    prov = StemProvenance.from_json(result["stems"][0]["provenance"])
    assert prov.parent_source_id == SOURCE_ID and prov.parent_pcm_sha256 == PCM_SHA
    assert prov.model_id == MID_SIDE_ID and prov.test_double is True
    assert result["stems"][0]["provenance_key"] == prov.cache_key()
    assert result["report"]["resum_error_db"] is not None
    assert (tmp_path / result["staging_dir"] / sep_job.MANIFEST_NAME).is_file()


def test_a_test_double_is_never_presented_as_real_separation(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(10_000))
    result = run_inline(params(tmp_path, media, 10_000))
    assert result["test_double"] is True and result["genuine_separation"] is False
    assert "not separate vocals" in result["notice"]
    assert {s["stem"] for s in result["stems"]}.isdisjoint({"vocals", "drums", "bass", "other"})
    prov = [StemProvenance.from_json(s["provenance"]) for s in result["stems"]]
    assert publishing_blockers(prov), "stems from a test double must never be publishable"


def test_a_test_double_is_refused_unless_a_test_allows_it(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(10_000))
    with pytest.raises(AudioError, match="test double"):
        run_inline(params(tmp_path, media, 10_000, allow_test_double=False))
    assert staging_entries(tmp_path) == []


def test_mono_media_is_mapped_to_the_model_channels(tmp_path: Path) -> None:
    audio = noise(10_000, channels=1)
    media = make_project(tmp_path, audio)
    result = run_inline(params(tmp_path, media, 10_000))
    center = sf.read(tmp_path / result["stems"][0]["path"], dtype="float32", always_2d=True)[0]
    assert center.shape == (10_000, 2)
    assert np.max(np.abs(center[:, 0] - audio[:, 0])) < 1e-5


# --- in-process: invalid input and refusals -------------------------------------------


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"model_id": "no-such-model"}, "Unknown separation model"),
        ({"backend": "directml"}, "supports cpu, not directml"),
        ({"sample_rate": 48000}, "sample rate differs"),
        ({"frames": 9_999}, "length differs"),
    ],
)
def test_bad_parameters_fail_clearly_and_leave_nothing(
    tmp_path: Path, over: dict[str, Any], message: str
) -> None:
    media = make_project(tmp_path, noise(10_000))
    with pytest.raises(AudioError, match=message):
        run_inline({**params(tmp_path, media, 10_000), **over})
    assert staging_entries(tmp_path) == []


def test_model_rate_mismatch_is_reported_not_resampled(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(10_000), rate=48000)
    with pytest.raises(AudioError, match="resampling is not part of this step"):
        run_inline(params(tmp_path, media, 10_000, sample_rate=48000))


def test_media_outside_the_working_copy_folder_is_refused(tmp_path: Path) -> None:
    make_project(tmp_path, noise(1000))
    sf.write(tmp_path / "outside.wav", noise(1000), RATE, subtype="FLOAT")
    with pytest.raises(AudioError, match="cache/media"):
        run_inline(params(tmp_path, "outside.wav", 1000))
    with pytest.raises(ValueError, match="escapes"):
        run_inline(params(tmp_path, "../x.wav", 1000))


def test_missing_corrupt_empty_and_surround_audio(tmp_path: Path) -> None:
    layout.ensure_layout(tmp_path)
    with pytest.raises(AudioError, match="missing"):
        run_inline(params(tmp_path, f"{layout.MEDIA}/none.wav", 1000))
    bad = tmp_path / layout.MEDIA / "bad.wav"
    bad.write_bytes(b"this is not audio" * 50)
    with pytest.raises(AudioError, match="Not a readable audio file"):
        run_inline(params(tmp_path, f"{layout.MEDIA}/bad.wav", 1000))
    # a truncated WAV: header promises more than the file holds
    good = make_project(tmp_path, noise(20_000), name="cut.wav")
    path = tmp_path / good
    path.write_bytes(path.read_bytes()[:20_000])
    with pytest.raises((AudioError, ValueError)):
        run_inline(params(tmp_path, good, 20_000))
    six = make_project(tmp_path, noise(5000, channels=6), name="six.wav")
    with pytest.raises(AudioError, match="6 channels"):
        run_inline(params(tmp_path, six, 5000))
    assert staging_entries(tmp_path) == []


def test_a_model_that_is_not_cleared_cannot_be_opened(tmp_path: Path) -> None:
    from dataclasses import replace

    from xsample.separation.rights import LicenseEvidence, Rights

    base = default_registry().info(MID_SIDE_ID)
    unresolved = replace(
        base,
        id="fake-real",
        test_double=False,
        license=LicenseEvidence(
            model="fake-real",
            code_license="MIT",
            weights_license=Rights.UNRESOLVED,
            commercial_use=Rights.UNRESOLVED,
            redistribution=Rights.UNRESOLVED,
            training_data=Rights.UNRESOLVED,
            outputs=Rights.UNRESOLVED,
            checked_on="2026-11-05",
        ),
    )
    reg = SeparatorRegistry()
    reg.register(unresolved, lambda _b: default_registry().open(MID_SIDE_ID, "local_edit"))
    media = make_project(tmp_path, noise(5000))
    with pytest.raises(AudioError, match="cannot be used for local_edit"):
        run_inline(params(tmp_path, media, 5000, model_id="fake-real"), registry=reg)
    assert staging_entries(tmp_path) == []


# --- in-process: cancellation, failure, cleanup ---------------------------------------


def test_cancellation_removes_the_staging_folder(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(60_000))
    ticks = {"n": 0}

    def cancelled() -> bool:
        ticks["n"] += 1
        return ticks["n"] > 4

    with pytest.raises(Cancelled):
        run_inline(params(tmp_path, media, 60_000), cancelled=cancelled)
    assert staging_entries(tmp_path) == []


def test_late_cancellation_during_finishing_also_cleans_up(tmp_path: Path) -> None:
    media = make_project(tmp_path, noise(8_000))
    state = {"segments_done": False}

    def cancelled() -> bool:
        return state["segments_done"]

    def progress(fraction: float, message: str) -> None:
        if fraction >= 0.97:
            state["segments_done"] = True

    with pytest.raises(Cancelled):
        run_inline(params(tmp_path, media, 8_000), cancelled=cancelled, progress=progress)
    assert staging_entries(tmp_path) == []


@pytest.mark.parametrize(
    ("model", "message"),
    [(BAD_SHAPE_ID, "has shape"), (NAN_ID, "NaN or infinite")],
)
def test_a_misbehaving_model_fails_and_leaves_no_files(
    tmp_path: Path, model: str, message: str
) -> None:
    media = make_project(tmp_path, noise(30_000))
    with pytest.raises(ValueError, match=message):
        run_inline(params(tmp_path, media, 30_000, model_id=model))
    assert staging_entries(tmp_path) == []


def test_cleanup_is_idempotent_and_rejects_unsafe_ids(tmp_path: Path) -> None:
    layout.ensure_layout(tmp_path)
    run_id = uuid.uuid4().hex
    folder = tmp_path / sep_job.STAGING / run_id
    folder.mkdir(parents=True)
    (folder / "x.wav").write_bytes(b"x")
    sep_job.cleanup(tmp_path, run_id)
    sep_job.cleanup(tmp_path, run_id)
    assert not folder.exists()
    for bad in ("..", "../..", "a" * 31, "A" * 32, "x/y", ""):
        with pytest.raises(ValueError):
            sep_job.cleanup(tmp_path, bad)


def test_sweep_removes_only_old_run_folders(tmp_path: Path) -> None:
    layout.ensure_layout(tmp_path)
    root = tmp_path / sep_job.STAGING
    root.mkdir(parents=True)
    old, fresh, kept = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
    for name in (old, fresh, kept):
        (root / name).mkdir()
        (root / name / "a.wav").write_bytes(b"x")
    stranger = root / "not-a-run"
    stranger.mkdir()
    long_ago = time.time() - 3 * 24 * 3600
    for name in (old, kept, "not-a-run"):
        os.utime(root / name, (long_ago, long_ago))
    assert sep_job.sweep_stale(tmp_path, keep={kept}) == 1
    assert sorted(c.name for c in root.iterdir()) == sorted([fresh, kept, "not-a-run"])


def test_sweep_never_removes_a_run_that_is_still_active(tmp_path: Path) -> None:
    """A long job's folder is old by the clock but its worker holds the marker open."""
    layout.ensure_layout(tmp_path)
    root = tmp_path / sep_job.STAGING
    live, dead = uuid.uuid4().hex, uuid.uuid4().hex
    for name in (live, dead):
        (root / name).mkdir(parents=True)
        (root / name / "center.wav").write_bytes(b"x")
        (root / name / sep_job.ACTIVE_MARKER).write_bytes(b"")
    long_ago = time.time() - 3 * 24 * 3600
    for name in (live, dead):
        os.utime(root / name, (long_ago, long_ago))
    with (root / live / sep_job.ACTIVE_MARKER).open("wb"):  # what the live worker does
        assert sep_job.sweep_stale(tmp_path, keep=set()) == 1
        assert (root / live / "center.wav").is_file(), "no file of the live run may go"
    assert not (root / dead).exists()


def test_a_second_job_does_not_disturb_a_running_one(tmp_path: Path, manager_factory: Any) -> None:
    manager = manager_factory(max_concurrent_jobs=2)
    audio = noise(RATE * 12)
    media = make_project(tmp_path, audio)
    first = manager.submit("separate_audio", params(tmp_path, media, len(audio), model_id=SLOW_ID))
    deadline = time.monotonic() + 30
    while manager.get(first.id)["progress"] < 0.05 and time.monotonic() < deadline:
        time.sleep(0.02)
    folder = tmp_path / sep_job.STAGING / first.params["run_id"]
    # make the running job's folder look abandoned, then let another job sweep
    long_ago = time.time() - 3 * 24 * 3600
    os.utime(folder, (long_ago, long_ago))
    second = manager.submit("separate_audio", params(tmp_path, media, len(audio)))
    assert wait_done(manager, second.id)["state"] == "succeeded"
    assert folder.is_dir()
    final = wait_done(manager, first.id)
    assert final["state"] == "succeeded", final["error"]
    for s in final["result"]["stems"]:
        assert file_sha(tmp_path / s["path"]) == s["sha256"]


def test_staged_output_is_marked_temporary_and_carries_everything_s2_needs(
    tmp_path: Path,
) -> None:
    media = make_project(tmp_path, noise(10_000))
    result = run_inline(params(tmp_path, media, 10_000))
    assert result["temporary"] is True and result["expires_after_s"] == sep_job.STALE_AFTER_S
    folder = tmp_path / result["staging_dir"]
    assert not (folder / sep_job.ACTIVE_MARKER).exists(), "a finished run releases its marker"
    for s in result["stems"]:
        assert s["path"].startswith(result["staging_dir"] + "/")
        assert {"sha256", "bytes", "frames", "sample_rate", "channels", "provenance"} <= set(s)


def test_sweep_never_follows_a_link_out_of_the_folder(tmp_path: Path) -> None:
    layout.ensure_layout(tmp_path)
    root = tmp_path / sep_job.STAGING
    root.mkdir(parents=True)
    target = tmp_path / "precious"
    target.mkdir()
    (target / "keep.txt").write_text("keep")
    link = root / uuid.uuid4().hex
    # A junction needs no privilege, unlike a symbolic link, and is the likelier trap on Windows.
    made = subprocess.run(
        [os.environ.get("COMSPEC", "cmd.exe"), "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        check=False,
    )
    if made.returncode != 0:
        pytest.skip("could not create a directory junction")
    long_ago = time.time() - 3 * 24 * 3600
    with contextlib.suppress(OSError):
        os.utime(link, (long_ago, long_ago))
    sep_job.sweep_stale(tmp_path, keep=set())
    sep_job.cleanup(tmp_path, link.name)
    assert (target / "keep.txt").read_text() == "keep"


# --- memory ---------------------------------------------------------------------------


def test_memory_does_not_grow_with_duration(tmp_path: Path) -> None:
    peaks = []
    for seconds in (10, 120):
        frames = seconds * RATE
        rng = np.random.default_rng(3)
        path = tmp_path / f"p{seconds}"
        layout.ensure_layout(path)
        media = path / layout.MEDIA / "m.wav"
        with sf.SoundFile(
            media, "w", samplerate=RATE, channels=2, format="WAV", subtype="FLOAT"
        ) as f:
            for _ in range(seconds):
                f.write((rng.standard_normal((RATE, 2)) * 0.1).astype(np.float32))
        tracemalloc.start()
        run_inline(params(path, f"{layout.MEDIA}/m.wav", frames))
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    # Waveform peaks grow with duration (about 0.25 B per frame for two stems); nothing else may.
    extra_frames = (120 - 10) * RATE
    assert peaks[1] - peaks[0] < 0.5 * extra_frames, peaks
    assert peaks[1] < 8 * 1024**2, peaks


def test_ram_estimate_depends_on_the_model_not_the_duration() -> None:
    info = default_registry().info(MID_SIDE_ID)
    assert sep_job.estimate_ram_bytes(info) < 400 * 1024**2
    short = kinds.SeparateParams.model_validate(params(Path("."), "cache/media/m.wav", 441_000))
    long = kinds.SeparateParams.model_validate(params(Path("."), "cache/media/m.wav", 26_460_000))
    spec = kinds.KINDS["separate_audio"]
    assert spec.est_ram_bytes(short) == spec.est_ram_bytes(long)
    assert spec.timeout_s is not None and spec.timeout_s(long) > spec.timeout_s(short)
    assert spec.timeout_s(long) <= 4 * 3600.0
    assert spec.est_vram_bytes(long) == 0 and spec.uses_gpu(long) is False


def test_parameters_are_strict() -> None:
    good = params(Path("."), "cache/media/m.wav", 1000)
    kinds.SeparateParams.model_validate(good)
    for bad in (
        {**good, "extra": 1},
        {**good, "run_id": "../../etc"},
        {**good, "model_id": "Bad Model!"},
        {**good, "overlap": 0.99},
        {**good, "backend": "cuda"},
        {**good, "frames": 0},
    ):
        with pytest.raises(ValueError):
            kinds.SeparateParams.model_validate(bad)


# --- real worker processes ------------------------------------------------------------


def wait_done(manager: JobManager, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
    return manager.wait(job_id, timeout=timeout)


def test_job_runs_in_a_separate_process_with_progress(tmp_path: Path, manager_factory: Any) -> None:
    manager = manager_factory()
    audio = noise(RATE * 8)
    media = make_project(tmp_path, audio)
    original = file_sha(tmp_path / media)
    job = manager.submit("separate_audio", params(tmp_path, media, len(audio)))
    seen: list[float] = []
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and manager.get(job.id)["state"] not in {
        "succeeded",
        "failed",
    }:
        progress = manager.get(job.id)["progress"]
        if not seen or progress != seen[-1]:
            seen.append(progress)
        time.sleep(0.01)
    final = manager.get(job.id)
    assert final["state"] == "succeeded", final["error"]
    assert final["worker_pid"] != os.getpid() and final["exit_code"] == 0
    assert seen == sorted(seen) and final["progress"] == 1.0
    result = final["result"]
    assert result["genuine_separation"] is False
    assert sorted(staging_entries(tmp_path)) == [result["run_id"]]
    for s in result["stems"]:
        assert s["frames"] == len(audio) and s["sample_rate"] == RATE
        assert file_sha(tmp_path / s["path"]) == s["sha256"]
    assert file_sha(tmp_path / media) == original
    assert final["peak_worker_memory_bytes"] and final["peak_worker_memory_bytes"] > 0


def test_cancellation_stops_the_worker_and_removes_partial_output(
    tmp_path: Path, manager_factory: Any
) -> None:
    manager = manager_factory()
    audio = noise(RATE * 20)  # ~430 segments at 20 ms each: far longer than the cancel delay
    media = make_project(tmp_path, audio)
    original = file_sha(tmp_path / media)
    p = params(tmp_path, media, len(audio), model_id=SLOW_ID)
    job = manager.submit("separate_audio", p)
    deadline = time.monotonic() + 30
    while manager.get(job.id)["progress"] < 0.05 and time.monotonic() < deadline:
        time.sleep(0.02)
    manager.cancel(job.id)
    final = wait_done(manager, job.id)
    assert final["state"] == "cancelled" and final["forced_termination"] is False
    assert final["progress"] < 1.0 and final["result"] is None
    assert staging_entries(tmp_path) == []
    assert file_sha(tmp_path / media) == original


def test_worker_crash_is_reported_and_the_engine_removes_the_leftovers(
    tmp_path: Path, settings: Any
) -> None:
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    try:
        audio = noise(RATE * 4)
        media = make_project(tmp_path, audio)
        original = file_sha(tmp_path / media)
        job = manager.submit(
            "separate_audio", params(tmp_path, media, len(audio), model_id=CRASH_ID)
        )
        final = wait_done(manager, job.id)
        assert final["state"] == "failed" and final["exit_code"] == 3
        assert staging_entries(tmp_path) == [], "the engine removes what a killed worker left"
        assert file_sha(tmp_path / media) == original
        # the engine keeps working: another job on the same project succeeds
        again = manager.submit("separate_audio", params(tmp_path, media, len(audio)))
        assert wait_done(manager, again.id)["state"] == "succeeded"
    finally:
        manager.shutdown()


def test_a_killed_worker_leaves_files_that_cleanup_removes(
    tmp_path: Path, manager_factory: Any
) -> None:
    manager = manager_factory()  # no engine hook: shows what a crash leaves behind
    audio = noise(RATE * 4)
    media = make_project(tmp_path, audio)
    p = params(tmp_path, media, len(audio), model_id=CRASH_ID)
    final = wait_done(manager, manager.submit("separate_audio", p).id)
    assert final["state"] == "failed"
    assert staging_entries(tmp_path) == [p["run_id"]]
    sep_job.cleanup(tmp_path, p["run_id"])
    assert staging_entries(tmp_path) == []


def test_timeout_kills_the_worker_and_cleanup_follows(
    tmp_path: Path, settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dataclasses.replace(kinds.KINDS["separate_audio"], timeout_s=lambda _p: 1.5)
    monkeypatch.setitem(kinds.KINDS, "separate_audio", spec)
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    try:
        audio = noise(RATE * 30)
        media = make_project(tmp_path, audio)
        job = manager.submit(
            "separate_audio", params(tmp_path, media, len(audio), model_id=SLOW_ID)
        )
        final = wait_done(manager, job.id)
        assert final["state"] == "failed" and "timed out" in final["error"]
        assert final["forced_termination"] is True
        assert staging_entries(tmp_path) == []
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"model_id": BAD_SHAPE_ID}, "has shape"),
        ({"allow_test_double": False}, "test double"),
        ({"model_id": "missing-model"}, "Unknown separation model"),
    ],
)
def test_failures_surface_as_failed_jobs(
    tmp_path: Path, manager_factory: Any, over: dict[str, Any], message: str
) -> None:
    manager = manager_factory()
    media = make_project(tmp_path, noise(RATE))
    final = wait_done(
        manager, manager.submit("separate_audio", params(tmp_path, media, RATE, **over)).id
    )
    assert final["state"] == "failed" and message in final["error"]
    assert staging_entries(tmp_path) == []


def test_invalid_audio_fails_the_job_without_a_crash(tmp_path: Path, manager_factory: Any) -> None:
    manager = manager_factory()
    layout.ensure_layout(tmp_path)
    (tmp_path / layout.MEDIA / "bad.wav").write_bytes(b"junk" * 100)
    final = wait_done(
        manager,
        manager.submit("separate_audio", params(tmp_path, f"{layout.MEDIA}/bad.wav", 1000)).id,
    )
    assert final["state"] == "failed" and "Not a readable audio file" in final["error"]
    assert final["exit_code"] == 1


def test_concurrent_jobs_do_not_interfere(tmp_path: Path, manager_factory: Any) -> None:
    manager = manager_factory(max_concurrent_jobs=2)
    audio = noise(RATE * 6)
    media = make_project(tmp_path, audio)
    original = file_sha(tmp_path / media)
    jobs = [manager.submit("separate_audio", params(tmp_path, media, len(audio))) for _ in range(3)]
    finals = [wait_done(manager, j.id) for j in jobs]
    assert all(f["state"] == "succeeded" for f in finals), [f["error"] for f in finals]
    run_ids = {f["result"]["run_id"] for f in finals}
    assert len(run_ids) == 3 and sorted(staging_entries(tmp_path)) == sorted(run_ids)
    digests = {tuple(s["pcm_sha256"] for s in f["result"]["stems"]) for f in finals}
    assert len(digests) == 1, "the same input and model must give identical stems"
    assert file_sha(tmp_path / media) == original


def test_the_kind_is_not_public_and_other_kinds_are_unchanged(manager_factory: Any) -> None:
    manager = manager_factory()
    with pytest.raises(JobRejectedError, match="cannot be submitted directly"):
        manager.submit("separate_audio", {}, public=True)
    with pytest.raises(JobRejectedError, match="invalid params"):
        manager.submit("separate_audio", {"nonsense": 1})
    assert wait_done(manager, manager.submit("test.steps", {"steps": 2}).id)["state"] == "succeeded"
