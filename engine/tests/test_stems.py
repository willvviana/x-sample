"""Persistent stems (S2, ADR-0020): format 4, promotion, recovery, integrity, backup."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from tests.audio_fixtures import write_wav
from xsample.audio import media
from xsample.audio.errors import AudioError
from xsample.config import EngineSettings
from xsample.maintenance import backup
from xsample.project import layout, ops, store
from xsample.project.model import (
    FORMAT_VERSION,
    Clip,
    Derivation,
    Project,
    Source,
    integrity_problems,
    unity_time_map,
)
from xsample.project.service import ProjectService
from xsample.project.store import InvalidProjectError, ProjectError
from xsample.project.verify import verify_sources
from xsample.separation import job as sep_job
from xsample.separation import promote
from xsample.separation.builtin import MID_SIDE_ID, SLOW_ID
from xsample.separation.provenance import StemProvenance, publishing_blockers
from xsample.separation.wavio import FloatWavWriter

RATE = 44100
SECONDS = 3


@pytest.fixture
def service(settings: EngineSettings) -> ProjectService:
    return ProjectService(settings)


def noise_wav(path: Path, seconds: float = SECONDS, seed: int = 4) -> Path:
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(seconds * RATE), 2)) * 0.1).astype(np.float32)
    return write_wav(path, data, RATE, "FLOAT")


def import_file(service: ProjectService, src: Path) -> str:
    root = service.root()
    incoming = service.new_incoming_path(src.suffix)
    incoming.write_bytes(src.read_bytes())
    result = media.import_audio(
        str(root), str(incoming), src.name, RATE, "keep", "import", None,
        lambda _f, _m: None, lambda: False,
    )  # fmt: skip
    service.apply_import(result, {"project_dir": str(root)})
    return str(result["source"]["id"])


@pytest.fixture
def project(service: ProjectService, tmp_path: Path) -> tuple[ProjectService, str]:
    service.create("Stems", RATE)
    return service, import_file(service, noise_wav(tmp_path / "mix.wav"))


def separate(
    service: ProjectService, source_id: str, model: str = MID_SIDE_ID, run_id: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = service.root()
    src = service.read(lambda _r, p: p.source(source_id))
    assert src.media is not None
    params = {
        "project_dir": str(root),
        "run_id": run_id or uuid.uuid4().hex,
        "source_id": source_id,
        "media_sha256": src.media.pcm_sha256,
    }
    result = sep_job.run_separation(
        project_dir=params["project_dir"],
        run_id=params["run_id"],
        source_id=source_id,
        media_path=src.media.path,
        media_sha256=src.media.pcm_sha256,
        sample_rate=RATE,
        frames=src.media.frames,
        model_id=model,
        purpose="local_edit",
        backend="cpu",
        overlap=None,
        allow_test_double=True,
        progress=lambda f, m: None,
        cancelled=lambda: False,
    )
    return result, params


def stem_sources(service: ProjectService) -> list[Source]:
    return service.read(lambda _r, p: [s for s in p.sources if s.derived is not None])


def staging(service: ProjectService) -> list[str]:
    base = service.root() / sep_job.STAGING
    return sorted(c.name for c in base.iterdir()) if base.exists() else []


def tree_state(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.endswith(".lock")
    }


def put_on_timeline(service: ProjectService, source_id: str) -> str:
    def change(p: Project) -> str:
        src = p.source(source_id)
        assert src.media is not None
        track = ops.add_track(p, "stem")
        clip = Clip(
            id=store.new_id("clp"),
            track_id=track.id,
            source_id=source_id,
            source_in=0,
            timeline_start=0,
            duration=src.media.frames,
            time_map=unity_time_map(0, 0, src.media.frames),
        )
        p.clips.append(clip)
        return clip.id

    return service.edit(change)


# --- the float WAV writer -----


def test_the_wav_writer_is_deterministic_and_readable_by_other_tools(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    data = rng.standard_normal((5000, 2)).astype(np.float32)
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for path in paths:
        w = FloatWavWriter(path, RATE, 2)
        w.write(data[:1234])
        w.write(data[1234:])
        w.close()
        w.close()
    assert paths[0].read_bytes() == paths[1].read_bytes()
    back, rate = sf.read(paths[0], dtype="float32", always_2d=True)
    assert rate == RATE and np.array_equal(back, data)
    info = sf.info(paths[0])
    assert info.subtype == "FLOAT" and info.frames == 5000
    probe = subprocess.run(
        [
            shutil.which("ffprobe") or "ffprobe",
            "-v", "error",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "json",
            str(paths[0]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "pcm_f32le" and stream["channels"] == 2


def test_identical_separations_give_identical_files(project: tuple[ProjectService, str]) -> None:
    service, src = project
    first, _ = separate(service, src)
    second, _ = separate(service, src)
    for a, b in zip(first["stems"], second["stems"], strict=True):
        assert a["sha256"] == b["sha256"] and a["pcm_sha256"] == b["pcm_sha256"]
        assert a["provenance_key"] == b["provenance_key"]


# --- S2a: format 4 and compatibility --------------------------------------------------------------


def downgrade(root: Path, version: int) -> None:
    """Rewrite the manifest the way an older engine wrote it."""
    path = root / layout.MANIFEST
    raw = json.loads(path.read_text("utf-8"))
    raw["format_version"] = version
    if version < 4:
        for s in raw["sources"]:
            s.pop("derived", None)
    for c in raw["clips"]:
        c.pop("link_id", None)  # format 5
    if version < 2:
        raw.pop("analysis", None)
    path.write_text(json.dumps(raw), "utf-8")


@pytest.mark.parametrize("version", [1, 2, 3])
def test_older_projects_load_unchanged_and_are_written_as_the_current_format(
    settings: EngineSettings, tmp_path: Path, version: int
) -> None:
    svc = ProjectService(settings)
    svc.create("Old", RATE)
    src_id = import_file(svc, noise_wav(tmp_path / "x.wav"))
    root = svc.root()
    svc.close()
    downgrade(root, version)
    assert json.loads((root / layout.MANIFEST).read_text("utf-8"))["format_version"] == version

    reopened = ProjectService(settings)
    view = reopened.open(str(root))
    assert view.format_version == version
    assert [s.id for s in view.sources] == [src_id] and view.sources[0].derived is None
    assert view.sources[0].status == "ok" and view.sources[0].origin == "import"
    reopened.save()
    written = json.loads((root / layout.MANIFEST).read_text("utf-8"))
    assert written["format_version"] == FORMAT_VERSION == 5
    assert written["sources"][0]["derived"] is None
    reopened.close()


def test_a_reader_that_only_knows_format_3_refuses_a_format_4_project(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _ = project
    root = service.root()
    service.close()
    monkeypatch.setattr(store, "FORMAT_VERSION", 3)  # what the previous release enforces
    with pytest.raises(InvalidProjectError, match="newer X-Sample"):
        store.load_project(root)


def derived(**over: Any) -> Derivation:
    base: dict[str, Any] = {
        "parent_source_id": "src_aaaaaaaaaaaa",
        "parent_pcm_sha256": "a" * 64,
        "stem": "center",
        "provenance_key": "b" * 32,
        "pcm_sha256": "c" * 64,
        "model_id": "m",
        "model_version": "1",
        "model_identity": "builtin:m:1",
        "backend": "cpu",
        "segment_samples": 4096,
        "overlap": 0.5,
        "created_at": "2026-11-05T00:00:00+00:00",
    }
    base.update(over)
    return Derivation(**base)


def test_source_origin_and_derivation_go_together(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    base = service.read(lambda _r, p: p.source(src_id)).model_dump()
    with pytest.raises(ValueError, match="go together"):
        Source(**{**base, "origin": "separation"})
    with pytest.raises(ValueError, match="go together"):
        Source(**{**base, "derived": derived().model_dump()})


def test_integrity_rules_for_derived_sources(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    service.apply_separation(result, params)
    good = service.read(lambda _r, p: p.model_copy(deep=True))
    assert integrity_problems(good) == []
    a, b = [s for s in good.sources if s.derived is not None]

    def problems(change: Any) -> str:
        p = good.model_copy(deep=True)
        change(p)
        return "; ".join(integrity_problems(p))

    assert "parent" in problems(
        lambda p: setattr(p.source(a.id).derived, "parent_source_id", "src_000000000000")
    )
    assert "stored as" in problems(
        lambda p: setattr(p.source(a.id), "stored_path", "sources/x.wav")
    )
    assert "stored file" in problems(
        lambda p: setattr(p.source(a.id).media, "path", "cache/media/x.wav")
    )
    assert "sample hash" in problems(
        lambda p: setattr(p.source(a.id).derived, "pcm_sha256", "d" * 64)
    )
    assert "provenance key" in problems(
        lambda p: setattr(p.source(a.id).derived, "provenance_key", "e" * 32)
    )

    def cycle(p: Project) -> None:
        p.source(a.id).derived.parent_source_id = b.id  # type: ignore[union-attr]
        p.source(b.id).derived.parent_source_id = a.id  # type: ignore[union-attr]

    assert "cycle" in problems(cycle)


# --- S2c/d: promotion -----


def test_promotion_adds_immutable_linked_stems_in_one_edit(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    original = service.read(lambda _r, p: p.source(src_id))
    original_files = {
        f: (root / f).read_bytes()
        for f in (original.stored_path, original.media.path)  # type: ignore[union-attr]
    }
    revision = service.view_required().revision
    result, params = separate(service, src_id)
    assert staging(service) == [params["run_id"]]

    report = service.apply_separation(result, params)

    assert sorted(report.added) == sorted(
        f"src_{e['provenance_key'][:12]}" for e in result["stems"]
    )
    view = service.view_required()
    assert view.revision == revision + 1, "one edit for all stems"
    stems = stem_sources(service)
    assert [s.derived.stem for s in stems if s.derived] == ["center", "sides"]
    history = service.read(lambda _r, p: p.history[-1])
    assert history.operation == "separation.add" and set(history.params["sources"]) == set(
        report.added
    )
    for s, entry in zip(stems, result["stems"], strict=True):
        assert s.origin == "separation" and s.media is not None and s.derived is not None
        assert s.stored_path == f"sources/{entry['sha256']}.wav" == s.media.path
        stored = root / s.stored_path
        assert hashlib.sha256(stored.read_bytes()).hexdigest() == s.sha256
        assert not os.access(stored, os.W_OK), "stems are read-only like originals"
        assert (root / s.media.peaks_path).is_file()
        assert s.derived.parent_source_id == src_id and s.derived.test_double is True
        assert s.derived.model_id == MID_SIDE_ID and s.derived.license["clearance"]
        assert (s.sample_rate, s.channels, s.media.frames) == (RATE, 2, original.media.frames)  # type: ignore[union-attr]
    assert {x.status for x in view.sources} == {"ok"}
    assert staging(service) == [], "staging is removed after promotion"
    for f, data in original_files.items():
        assert (root / f).read_bytes() == data, "the original audio is untouched"
    assert integrity_problems(service.read(lambda _r, p: p)) == []
    assert verify_sources(
        str(root), [s.model_dump() for s in view.sources], lambda *_: None, lambda: False
    )["ok"]


def test_test_double_stems_can_never_be_published(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    chain = [
        StemProvenance(
            schema=1,
            stem=s.derived.stem,
            parent_source_id=src_id,
            parent_pcm_sha256=s.derived.parent_pcm_sha256,
            model_id=s.derived.model_id,
            model_version=s.derived.model_version,
            model_identity=s.derived.model_identity,
            backend=s.derived.backend,
            segment_samples=s.derived.segment_samples,
            overlap=s.derived.overlap,
            resum_error_db=s.derived.resum_error_db,
            test_double=s.derived.test_double,
            license=s.derived.license,
        )
        for s in stem_sources(service)
        if s.derived is not None
    ]
    assert publishing_blockers(chain)


def test_promotion_is_idempotent(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    service.apply_separation(result, params)
    revision = service.view_required().revision
    history = len(service.read(lambda _r, p: p.history))

    again = service.apply_separation(result, params)  # the same job result, applied twice
    assert again.added == [] and len(again.existing) == 2

    rerun, rerun_params = separate(service, src_id)  # a fresh run of the same separation
    third = service.apply_separation(rerun, rerun_params)
    assert third.added == [] and len(third.existing) == 2
    assert [e["sha256"] for e in rerun["stems"]] == [e["sha256"] for e in result["stems"]]
    assert service.view_required().revision == revision, "no manifest write for a repeat"
    assert len(service.read(lambda _r, p: p.history)) == history
    assert len(stem_sources(service)) == 2 and staging(service) == []


def test_different_models_give_different_stems(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id, MID_SIDE_ID))
    service.apply_separation(*separate(service, src_id, SLOW_ID))
    stems = stem_sources(service)
    assert len(stems) == 4 and len({s.id for s in stems}) == 4
    assert {s.derived.model_id for s in stems if s.derived} == {MID_SIDE_ID, SLOW_ID}


def test_a_crash_between_moving_files_and_the_edit_is_recoverable(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    before = (root / layout.MANIFEST).read_bytes()

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("power loss")

    with monkeypatch.context() as m:
        m.setattr(service, "edit", boom)
        with pytest.raises(RuntimeError, match="power loss"):
            service.apply_separation(result, params)
    assert (root / layout.MANIFEST).read_bytes() == before, "the project did not change"
    assert stem_sources(service) == []
    placed = [root / layout.SOURCES / f"{e['sha256']}.wav" for e in result["stems"]]
    assert all(p.is_file() for p in placed), "files were moved before the crash"
    assert staging(service) == [params["run_id"]], "the run's record is kept for recovery"

    # an engine that restarts and opens the project finishes the job
    service.close()
    reopened = ProjectService(service._settings)
    reopened.open(str(root))
    assert len(stem_sources(reopened)) == 2
    assert staging(reopened) == []
    assert {s.status for s in reopened.view_required().sources} == {"ok"}


def test_a_repeat_after_a_crash_adopts_the_placed_files(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    with monkeypatch.context() as m:
        m.setattr(service, "edit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("x")))
        with pytest.raises(RuntimeError):
            service.apply_separation(result, params)
    report = service.apply_separation(result, params)
    assert len(report.added) == 2 and len(report.adopted) == 2
    assert len(stem_sources(service)) == 2 and staging(service) == []


def test_one_bad_stem_promotes_nothing(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    before = tree_state(root)
    sides = root / result["stems"][1]["path"]
    data = bytearray(sides.read_bytes())
    data[200] ^= 0xFF  # flip a sample byte in the second stem
    sides.write_bytes(bytes(data))
    with pytest.raises(promote.PromotionError, match="SHA-256 differs"):
        service.apply_separation(result, params)
    assert stem_sources(service) == []
    for e in result["stems"]:
        assert not (root / layout.SOURCES / f"{e['sha256']}.wav").exists(), "nothing was placed"
    assert staging(service) == [], "the unusable run is discarded"
    after = tree_state(root)
    assert {k for k in after if k.startswith(layout.SOURCES)} == {
        k for k in before if k.startswith(layout.SOURCES)
    }


@pytest.mark.parametrize(
    ("field", "message"),
    [("sha256", "SHA-256 differs"), ("pcm_sha256", "sample hash differs"),
     ("frames", "geometry differs"), ("peaks_sha256", "waveform data differs")],
)  # fmt: skip
def test_the_job_result_must_match_the_files(
    project: tuple[ProjectService, str], field: str, message: str
) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    entry = result["stems"][0]
    entry[field] = ("0" * 64) if isinstance(entry[field], str) else entry[field] + 1
    with pytest.raises(promote.PromotionError, match=message):
        service.apply_separation(result, params)
    assert stem_sources(service) == [] and staging(service) == []


def test_staged_paths_outside_the_run_folder_are_refused(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    result["stems"][0]["path"] = "sources/elsewhere.wav"
    with pytest.raises(promote.PromotionError, match="unexpected staged file location"):
        service.apply_separation(result, params)


def test_stems_of_another_sample_rate_are_refused(settings: EngineSettings, tmp_path: Path) -> None:
    svc = ProjectService(settings)
    svc.create("Other", RATE)
    src_id = import_file(svc, noise_wav(tmp_path / "x.wav"))
    result, params = separate(svc, src_id)
    for e in result["stems"]:
        e["sample_rate"] = 48000
    with pytest.raises(promote.PromotionError):
        svc.apply_separation(result, params)


def test_concurrent_promotions_of_the_same_stems_add_them_once(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    runs = [separate(service, src_id) for _ in range(4)]
    errors: list[BaseException] = []
    reports: list[Any] = []
    gate = threading.Barrier(len(runs))

    def go(result: dict[str, Any], params: dict[str, Any]) -> None:
        try:
            gate.wait()
            reports.append(service.apply_separation(result, params))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=go, args=r) for r in runs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert sum(len(r.added) for r in reports) == 2, "exactly one promotion adds the two stems"
    assert len(stem_sources(service)) == 2 and staging(service) == []
    assert integrity_problems(service.read(lambda _r, p: p)) == []


def test_concurrent_promotions_of_different_models_both_land(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    runs = [separate(service, src_id, MID_SIDE_ID), separate(service, src_id, SLOW_ID)]
    threads = [threading.Thread(target=service.apply_separation, args=r) for r in runs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(stem_sources(service)) == 4 and staging(service) == []


def test_a_project_closed_during_the_job_is_never_modified(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    service.close()
    manifest = (root / layout.MANIFEST).read_bytes()
    sources_before = sorted(p.name for p in (root / layout.SOURCES).iterdir())
    peaks_before = sorted(p.name for p in (root / layout.PEAKS).iterdir())

    report = service.apply_separation(result, params)

    assert report.discarded and report.added == []
    assert (root / layout.MANIFEST).read_bytes() == manifest
    assert sorted(p.name for p in (root / layout.SOURCES).iterdir()) == sources_before
    assert sorted(p.name for p in (root / layout.PEAKS).iterdir()) == peaks_before
    assert not (root / sep_job.STAGING / params["run_id"]).exists(), "temporary stems discarded"


def test_a_different_project_opened_during_the_job_is_not_touched(
    settings: EngineSettings, project: tuple[ProjectService, str]
) -> None:
    service, src_id = project
    first = service.root()
    result, params = separate(service, src_id)
    service.close()
    service.create("Second", RATE)
    second = service.root()
    manifest = (second / layout.MANIFEST).read_bytes()
    report = service.apply_separation(result, params)
    assert report.discarded and (second / layout.MANIFEST).read_bytes() == manifest
    assert stem_sources(service) == [] and not (first / sep_job.STAGING / params["run_id"]).exists()


# --- disk space -----


def test_separation_refuses_to_start_without_disk_space(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, src_id = project
    monkeypatch.setattr("xsample.separation.disk.free_bytes", lambda _p: 1024**2)
    with pytest.raises(AudioError, match="Not enough disk space for the separated stems"):
        separate(service, src_id)
    assert staging(service) == []


def test_promotion_checks_disk_space_and_changes_nothing_when_short(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    before = (root / layout.MANIFEST).read_bytes()
    monkeypatch.setattr("xsample.separation.disk.free_bytes", lambda _p: 1024**2)
    with pytest.raises(AudioError, match="Not enough disk space for adding the stems"):
        service.apply_separation(result, params)
    assert (root / layout.MANIFEST).read_bytes() == before and stem_sources(service) == []
    for e in result["stems"]:
        assert not (root / layout.SOURCES / f"{e['sha256']}.wav").exists(), "nothing was placed"
    assert staging(service) == []


def test_the_disk_margin_scales_with_the_request() -> None:
    from xsample.separation import disk

    with pytest.raises(AudioError, match="safety margin"):
        disk.require_free(Path("."), 10**15, "a very large thing")
    disk.require_free(Path("."), 1, "a tiny thing")


# --- removal -----


def test_a_referenced_stem_cannot_be_removed(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, b = stem_sources(service)
    clip = put_on_timeline(service, a.id)
    with pytest.raises(ProjectError, match=f"clip {clip}"):
        service.remove_stem(a.id)

    def add_sample(p: Project) -> None:
        from xsample.project.model import Sample

        p.samples.append(Sample(id="smp_1", name="hit", source_id=b.id, source_in=0, duration=100,
                                created_at=store.now_iso()))  # fmt: skip

    service.edit(add_sample)
    with pytest.raises(ProjectError, match="sample 'hit'"):
        service.remove_stem(b.id)
    assert len(stem_sources(service)) == 2


def test_a_stem_with_corrections_or_children_cannot_be_removed(
    project: tuple[ProjectService, str],
) -> None:
    from xsample.project.model import AnalysisCorrections

    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    service.edit(lambda p: p.analysis.__setitem__(a.id, AnalysisCorrections()))
    with pytest.raises(ProjectError, match="analysis corrections"):
        service.remove_stem(a.id)
    with pytest.raises(ProjectError, match="Only separated stems"):
        service.remove_stem(src_id)


def test_removing_an_unused_stem_keeps_its_files_and_can_be_restored(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    service.apply_separation(result, params)
    a, _ = stem_sources(service)
    service.remove_stem(a.id)
    assert [s.id for s in stem_sources(service)] == [stem_sources(service)[0].id]
    assert len(stem_sources(service)) == 1
    last = service.read(lambda _r, p: p.history[-1])
    assert last.operation == "separation.remove" and last.params["source"] == a.id
    assert (root / a.stored_path).is_file(), "an edit never deletes audio"

    again, again_params = separate(service, src_id)
    report = service.apply_separation(again, again_params)
    assert report.added == [a.id] and report.adopted == [a.id]
    assert len(stem_sources(service)) == 2


# --- missing and damaged files -----


def test_a_missing_stem_does_not_stop_the_project_opening(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, b = stem_sources(service)
    clip = put_on_timeline(service, a.id)
    root = service.root()
    service.close()
    (root / a.stored_path).chmod(stat.S_IWRITE)
    (root / a.stored_path).unlink()

    reopened = ProjectService(service._settings)
    view = reopened.open(str(root))
    status = {s.id: s.status for s in view.sources}
    assert status[a.id] == "missing_original" and status[b.id] == "ok" and status[src_id] == "ok"
    assert any("separated stem" in i and "missing" in i for i in view.issues)
    with pytest.raises(ProjectError, match="missing"):
        reopened.mix_plan()
    report = verify_sources(
        str(root), [s.model_dump() for s in view.sources], lambda *_: None, lambda: False
    )
    assert (
        not report["ok"]
        and "original file is missing"
        in next(r for r in report["sources"] if r["id"] == a.id)["issues"]
    )
    assert clip


def test_a_modified_stem_fails_clearly_instead_of_playing(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    put_on_timeline(service, a.id)
    root = service.root()
    assert service.mix_plan()  # intact stems play
    path = root / a.stored_path
    path.chmod(stat.S_IWRITE)
    data = bytearray(path.read_bytes())
    data[1000] ^= 0x55  # same size, different content
    path.write_bytes(bytes(data))

    assert {s.id: s.status for s in service.view_required().sources}[a.id] == "ok"  # cheap check
    with pytest.raises(ProjectError, match="no longer matches its checksum"):
        service.mix_plan()
    report = verify_sources(
        str(root), [s.model_dump() for s in service.view_required().sources],
        lambda *_: None, lambda: False,
    )  # fmt: skip
    assert (
        "original file content no longer matches its checksum"
        in next(r for r in report["sources"] if r["id"] == a.id)["issues"]
    )


def test_a_truncated_stem_is_reported_damaged(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    put_on_timeline(service, a.id)
    path = service.root() / a.stored_path
    path.chmod(stat.S_IWRITE)
    path.write_bytes(path.read_bytes()[:5000])
    view = service.view_required()
    assert {s.id: s.status for s in view.sources}[a.id] == "damaged"
    assert any("damaged" in i for i in view.issues)
    with pytest.raises(ProjectError, match="size changed"):
        service.mix_plan()


def test_a_damaged_stem_is_repaired_by_running_the_same_separation(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    result, params = separate(service, src_id)
    service.apply_separation(result, params)
    a, _ = stem_sources(service)
    put_on_timeline(service, a.id)
    path = service.root() / a.stored_path
    path.chmod(stat.S_IWRITE)
    path.write_bytes(b"garbage")
    with pytest.raises(ProjectError):
        service.mix_plan()

    again, again_params = separate(service, src_id)
    report = service.apply_separation(again, again_params)
    assert report.repaired == [a.id] and report.added == []
    assert hashlib.sha256(path.read_bytes()).hexdigest() == a.sha256, "the same bytes come back"
    assert service.mix_plan() and not os.access(path, os.W_OK)
    assert {s.status for s in service.view_required().sources} == {"ok"}


def test_waveform_data_of_a_stem_rebuilds_without_a_second_copy_of_the_audio(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    assert a.media is not None
    cache_before = sorted(p.name for p in (root / layout.MEDIA).iterdir())
    (root / a.media.peaks_path).unlink()
    assert {s.id: s.status for s in service.view_required().sources}[a.id] == "needs_rebuild"

    result = media.import_audio(
        str(root), "", a.original_name, RATE, "keep", "separation", None,
        lambda _f, _m: None, lambda: False, rebuild_stored_path=a.stored_path,
    )  # fmt: skip
    service.apply_import(result, {"project_dir": str(root), "rebuild_source_id": a.id})

    now = service.read(lambda _r, p: p.source(a.id))
    assert now.media is not None and now.media.path == a.stored_path
    assert now.media.pcm_sha256 == a.media.pcm_sha256
    assert (root / now.media.peaks_path).is_file()
    assert sorted(p.name for p in (root / layout.MEDIA).iterdir()) == cache_before
    assert {s.status for s in service.view_required().sources} == {"ok"}


def test_rebuilding_a_stem_checks_its_checksum(project: tuple[ProjectService, str]) -> None:
    service, src_id = project
    root = service.root()
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    (root / a.stored_path).chmod(stat.S_IWRITE)
    (root / a.stored_path).write_bytes((root / a.stored_path).read_bytes()[:-4] + b"\0\0\0\0")
    with pytest.raises(AudioError, match="no longer matches its checksum"):
        media.import_audio(
            str(root), "", a.original_name, RATE, "keep", "separation", None,
            lambda _f, _m: None, lambda: False, rebuild_stored_path=a.stored_path,
        )  # fmt: skip


# --- backup and restore -----


def test_backup_and_restore_keep_stems_and_provenance(
    settings: EngineSettings, project: tuple[ProjectService, str], tmp_path: Path
) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    stems = stem_sources(service)
    put_on_timeline(service, stems[0].id)
    root = service.root()
    manifest = json.loads((root / layout.MANIFEST).read_text("utf-8"))
    service.close()

    full = tmp_path / "full.xsbackup"
    lean = tmp_path / "lean.xsbackup"
    roots = backup.Roots(settings.data_dir, settings.projects_dir)
    backup.create(full, roots, ("projects",))
    backup.create(lean, roots, ("projects",), skip_regenerable=True)
    assert backup.verify(full).ok and backup.verify(lean).ok

    for archive, rebuild_needed in ((full, False), (lean, True)):
        dest = backup.Roots(tmp_path / f"d-{archive.stem}", tmp_path / f"p-{archive.stem}")
        result = backup.restore(archive, dest)
        assert result.ok, result.units
        unit = result.units[0]
        assert unit.checks["integrity_problems"] == []
        restored = dest.projects_dir / root.name
        for s in stems:
            file = restored / s.stored_path
            assert hashlib.sha256(file.read_bytes()).hexdigest() == s.sha256, "stem audio survives"
        got = json.loads((restored / layout.MANIFEST).read_text("utf-8"))
        for old, new in zip(manifest["sources"], got["sources"], strict=True):
            assert old.get("derived") == new.get("derived"), "provenance survives"

        svc = ProjectService(settings)
        view = svc.open(str(restored))
        derived_views = [s for s in view.sources if s.derived is not None]
        assert len(derived_views) == 2
        if rebuild_needed:
            # Regenerable data is left out of lean backups: the imported audio's decoded copy
            # and every waveform. A stem needs only its waveform, with no second audio copy.
            assert {s.status for s in derived_views} == {"needs_rebuild"}
            for s in derived_views:
                r = media.import_audio(
                    str(restored), "", s.original_name, RATE, "keep", "separation", None,
                    lambda _f, _m: None, lambda: False, rebuild_stored_path=s.stored_path,
                )  # fmt: skip
                svc.apply_import(r, {"project_dir": str(restored), "rebuild_source_id": s.id})
            plain = next(s for s in view.sources if s.derived is None)
            r = media.import_audio(
                str(restored), "", plain.original_name, RATE, "keep", "import", None,
                lambda _f, _m: None, lambda: False, rebuild_stored_path=plain.stored_path,
            )  # fmt: skip
            svc.apply_import(r, {"project_dir": str(restored), "rebuild_source_id": plain.id})
        assert {s.status for s in svc.view_required().sources} == {"ok"}
        assert svc.mix_plan()
        svc.close()


def test_restore_rejects_a_tampered_stem(
    settings: EngineSettings, project: tuple[ProjectService, str], tmp_path: Path
) -> None:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    root = service.root()
    service.close()
    archive = tmp_path / "t.xsbackup"
    backup.create(archive, backup.Roots(settings.data_dir, settings.projects_dir), ("projects",))
    import zipfile

    forged = tmp_path / "forged.xsbackup"
    with zipfile.ZipFile(archive) as zin, zipfile.ZipFile(forged, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(a.stored_path.split("/")[-1]):
                data = data[:-1] + bytes([data[-1] ^ 1])
            zout.writestr(item, data)
    assert not backup.verify(forged).ok
    dest = backup.Roots(tmp_path / "x", tmp_path / "y")
    with pytest.raises(backup.BackupError, match="SHA-256 does not match"):
        backup.restore(forged, dest)
    assert not (tmp_path / "y" / root.name).exists(), "a tampered archive restores nothing"


# --- the engine end to end -----


def test_a_real_job_ends_with_stems_in_the_project(
    settings: EngineSettings, tmp_path: Path
) -> None:
    from xsample.api.app import EngineState

    state = EngineState(settings)
    try:
        state.project.create("Engine", RATE)
        src_id = import_file(state.project, noise_wav(tmp_path / "e.wav"))
        src = state.project.read(lambda _r, p: p.source(src_id))
        assert src.media is not None
        job = state.jobs.submit(
            "separate_audio",
            {
                "project_dir": str(state.project.root()),
                "run_id": uuid.uuid4().hex,
                "source_id": src_id,
                "media_path": src.media.path,
                "media_sha256": src.media.pcm_sha256,
                "sample_rate": RATE,
                "frames": src.media.frames,
                "model_id": MID_SIDE_ID,
                "allow_test_double": True,
            },
        )
        final = state.jobs.wait(job.id, timeout=60)
        assert final["state"] == "succeeded", final["error"]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not stem_sources(state.project):
            time.sleep(0.05)
        assert len(stem_sources(state.project)) == 2
        assert staging(state.project) == []
    finally:
        state.jobs.shutdown()


def test_a_job_that_ends_after_the_project_closed_leaves_the_project_alone(
    settings: EngineSettings, tmp_path: Path
) -> None:
    from xsample.api.app import EngineState

    state = EngineState(settings)
    try:
        state.project.create("Closing", RATE)
        src_id = import_file(state.project, noise_wav(tmp_path / "e.wav", seconds=20))
        src = state.project.read(lambda _r, p: p.source(src_id))
        assert src.media is not None
        root = state.project.root()
        params = {
            "project_dir": str(root),
            "run_id": uuid.uuid4().hex,
            "source_id": src_id,
            "media_path": src.media.path,
            "media_sha256": src.media.pcm_sha256,
            "sample_rate": RATE,
            "frames": src.media.frames,
            "model_id": SLOW_ID,
            "allow_test_double": True,
        }
        job = state.jobs.submit("separate_audio", params)
        while state.jobs.get(job.id)["progress"] < 0.05:
            time.sleep(0.02)
        state.project.close()
        manifest = (root / layout.MANIFEST).read_bytes()
        final = state.jobs.wait(job.id, timeout=120)
        assert final["state"] == "succeeded"
        assert (root / layout.MANIFEST).read_bytes() == manifest
        assert not (root / sep_job.STAGING / params["run_id"]).exists()
    finally:
        state.jobs.shutdown()


# --- pre-commit review additions: integrity memo, promotion edge cases, publishing -----------


def _tamper_keeping_mtime(path: Path) -> None:
    """Same size and same modification time, different content (the memo's blind spot)."""
    st = path.stat()
    path.chmod(stat.S_IWRITE)
    data = bytearray(path.read_bytes())
    data[1000] ^= 0x55
    path.write_bytes(bytes(data))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_exports_rehash_stems_even_when_size_and_mtime_were_preserved(
    project: tuple[ProjectService, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from xsample.project import integrity

    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    a, _ = stem_sources(service)
    put_on_timeline(service, a.id)
    root = service.root()
    assert service.mix_plan()  # a preview warms the memo

    _tamper_keeping_mtime(root / a.stored_path)

    # Documented limit: inside the memo window a preview cannot see this edit ...
    assert service.mix_plan()
    # ... but anything that produces a kept result re-hashes and refuses immediately.
    with pytest.raises(ProjectError, match="no longer matches its checksum"):
        service.read(lambda r, p: ops.mix_plan(p, r))
    # ... and once the memo expires previews catch it too.
    monkeypatch.setattr(integrity, "MEMO_TTL_S", 0.0)
    with pytest.raises(ProjectError, match="no longer matches its checksum"):
        service.mix_plan()


def test_a_corrupt_leftover_destination_is_replaced_from_the_good_staged_file(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    entry = result["stems"][0]
    dest = root / layout.SOURCES / f"{entry['sha256']}.wav"
    dest.write_bytes(b"left by a crashed run")  # wrong content at the content-addressed name

    report = service.apply_separation(result, params)

    assert len(report.added) == 2 and entry["sha256"] in {s.sha256 for s in stem_sources(service)}
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == entry["sha256"]
    assert {s.status for s in service.view_required().sources} == {"ok"}


def test_a_corrupt_destination_without_its_staged_file_registers_nothing(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    entry = result["stems"][0]
    (root / layout.SOURCES / f"{entry['sha256']}.wav").write_bytes(b"bad")
    (root / entry["path"]).unlink()  # the staged copy is gone too
    manifest = (root / layout.MANIFEST).read_bytes()

    with pytest.raises(promote.PromotionError):
        service.apply_separation(result, params)

    assert (root / layout.MANIFEST).read_bytes() == manifest, "manifest byte-for-byte unchanged"
    assert stem_sources(service) == []


def test_failed_validation_leaves_the_manifest_bytes_unchanged(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    root = service.root()
    result, params = separate(service, src_id)
    manifest = (root / layout.MANIFEST).read_bytes()
    staged = root / result["stems"][1]["path"]
    staged.write_bytes(staged.read_bytes()[:-4])  # truncated

    with pytest.raises(promote.PromotionError):
        service.apply_separation(result, params)

    assert (root / layout.MANIFEST).read_bytes() == manifest
    assert stem_sources(service) == []


def test_test_doubles_and_unresolved_rights_are_not_publishable(
    project: tuple[ProjectService, str],
) -> None:
    from xsample.separation.provenance import blockers_for_derived

    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    stems = [s.derived for s in stem_sources(service) if s.derived is not None]
    assert stems
    for d in stems:
        assert any("test double" in r for r in blockers_for_derived(d))

    base = stems[0]
    ev = dict(base.license)
    ev_keys = ("weights_license", "commercial_use", "redistribution", "training_data", "outputs")
    for key in ev_keys:
        ev[key] = "unresolved"
    unresolved = base.model_copy(update={"test_double": False, "license": ev})
    assert any("not confirmed" in r for r in blockers_for_derived(unresolved))
    ev = dict(ev)
    for key in ev_keys:
        ev[key] = "confirmed"
    cleared = base.model_copy(update={"test_double": False, "license": ev})
    assert blockers_for_derived(cleared) == []
    ev["training_data"] = "unresolved"
    assert blockers_for_derived(cleared.model_copy(update={"license": ev}))
