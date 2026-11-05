"""Portable backups: round trip, integrity, path safety, secrets, conflicts, compatibility."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from tests.maintenance_fixtures import MODEL_BYTES, SOURCE_BYTES, fake_manifest, sha
from xsample.config import EngineSettings
from xsample.maintenance import backup
from xsample.project.store import ProjectLock

__all__ = ["fake_manifest"]
NAME = "Démo song ü"


@pytest.fixture
def project_dir(
    client: TestClient, auth: dict[str, str], settings: EngineSettings, tmp_path: Path
) -> Path:
    """A real project with one imported source, created through the API and closed."""
    r = client.post("/api/projects", headers=auth, json={"name": NAME, "sample_rate": 44100})
    assert r.status_code == 200, r.text
    wav = write_wav(tmp_path / "tone ä.wav", sine_array(2.0, 44100, (440.0,)), 44100)
    r = client.post(
        "/api/project/import", headers=auth, params={"filename": wav.name}, content=wav.read_bytes()
    )
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    assert client.post("/api/project/save", headers=auth).status_code == 200
    assert client.post("/api/project/close", headers=auth).status_code in (200, 204)
    (root,) = [d for d in settings.projects_dir.iterdir() if d.is_dir()]
    return root


def _roots(base: Path, settings: EngineSettings | None = None) -> backup.Roots:
    if settings is not None:
        return backup.Roots(settings.data_dir, settings.projects_dir)
    return backup.Roots(base / "data", base / "projects")


def _seed_models(data_dir: Path) -> None:
    (data_dir / "models" / "fake-model").mkdir(parents=True)
    (data_dir / "models" / "fake-model" / "fake.onnx").write_bytes(MODEL_BYTES)
    (data_dir / "models" / "registry.json").write_text('{"models": []}', "utf-8")
    (data_dir / "models" / "stray.onnx").write_bytes(b"not in the manifest")
    (data_dir / "model-sources" / "fake-ckpt").mkdir(parents=True)
    (data_dir / "model-sources" / "fake-ckpt" / "fake.ckpt").write_bytes(SOURCE_BYTES)


def test_round_trip_restores_and_verifies(
    tmp_path: Path, settings: EngineSettings, project_dir: Path, fake_manifest: Any
) -> None:
    _seed_models(settings.data_dir)
    (project_dir / ".env").write_text("SECRET=1", "utf-8")
    (project_dir / "key.pem").write_text("-----BEGIN-----", "utf-8")
    (project_dir / "cache" / "tmp" / "scratch.bin").write_bytes(b"x")
    archive = tmp_path / "out" / "state.xsbackup"
    report = backup.create(archive, _roots(tmp_path, settings), git_commit="abc123")
    assert report.projects == [project_dir.name]
    reasons = {s.reason for s in report.skipped}
    assert {"secret", "transient", "not in the model manifest"} <= reasons
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    assert not any(n.endswith((".env", ".pem", ".xsample.lock", "scratch.bin")) for n in names)
    assert not any("registry.json" in n or "stray.onnx" in n for n in names)
    assert (archive.parent / "state.xsbackup.sha256").is_file()

    checked = backup.verify(archive)
    assert checked.ok, checked.problems
    assert checked.archive_sha256_matches is True
    assert checked.manifest is not None and checked.manifest.git_commit == "abc123"
    assert checked.manifest.versions["project_format"] >= 3

    dest = backup.Roots(tmp_path / "new" / "data", tmp_path / "new" / "projects")
    result = backup.restore(archive, dest)
    assert result.ok, result.units
    by_cat = {u.category: u for u in result.units}
    assert by_cat["projects"].action == "restored"
    assert by_cat["projects"].checks["integrity_problems"] == []
    assert by_cat["projects"].checks["source_issues"] == []
    assert by_cat["models"].action == "restored"
    assert by_cat["model-sources"].action == "restored"
    assert (dest.data_dir / "models" / "fake-model" / "fake.onnx").read_bytes() == MODEL_BYTES
    registry = json.loads((dest.data_dir / "models" / "registry.json").read_text("utf-8"))
    assert [m["id"] for m in registry["models"]] == ["fake-model"]
    restored = dest.projects_dir / project_dir.name
    original = project_dir / "project.json"
    assert (restored / "project.json").read_bytes() == original.read_bytes()
    assert not (restored / ".env").exists()

    again = backup.restore(archive, dest)  # idempotent
    assert again.ok
    assert {u.action for u in again.units} <= {"unchanged", "restored"}
    assert next(u for u in again.units if u.category == "projects").action == "unchanged"
    assert not list(dest.projects_dir.glob(".xsrestore-*"))


def test_restored_project_opens_in_the_engine(
    tmp_path: Path, settings: EngineSettings, project_dir: Path, client: TestClient,
    auth: dict[str, str], fake_manifest: Any,
) -> None:  # fmt: skip
    archive = tmp_path / "p.xsbackup"
    backup.create(archive, _roots(tmp_path, settings), ("projects",))
    dest = backup.Roots(settings.data_dir, tmp_path / "restored")
    assert backup.restore(archive, dest).ok
    r = client.post(
        "/api/projects/open", headers=auth, json={"path": str(dest.projects_dir / project_dir.name)}
    )
    assert r.status_code == 200, r.text
    view = r.json()
    assert view["name"] == NAME and len(view["sources"]) == 1
    assert view["sources"][0]["status"] == "ok"  # original, decoded media and peaks present
    render = client.get("/api/project/render", headers=auth, params={"start": 0, "end": 4410})
    assert render.status_code == 200 and render.content[:4] == b"RIFF"


def test_conflicts_and_replace(
    tmp_path: Path, settings: EngineSettings, project_dir: Path, fake_manifest: Any
) -> None:
    archive = tmp_path / "a.xsbackup"
    backup.create(archive, _roots(tmp_path, settings), ("projects",))
    dest = backup.Roots(tmp_path / "d", tmp_path / "p")
    assert backup.restore(archive, dest).ok
    target = dest.projects_dir / project_dir.name / "project.json"
    target.write_text(target.read_text("utf-8").replace(NAME, "Edited"), "utf-8")

    result = backup.restore(archive, dest)
    assert not result.ok
    assert result.units[0].action == "conflict"
    assert "Edited" in target.read_text("utf-8")  # nothing overwritten

    result = backup.restore(archive, dest, replace=True)
    assert result.ok and result.units[0].action == "replaced"
    assert NAME in target.read_text("utf-8")
    kept = list(dest.projects_dir.glob(f"{project_dir.name}.pre-restore-*"))
    assert len(kept) == 1 and "Edited" in (kept[0] / "project.json").read_text("utf-8")


def test_open_project_is_not_backed_up(
    tmp_path: Path, settings: EngineSettings, project_dir: Path
) -> None:
    lock = ProjectLock(project_dir)
    lock.acquire()
    try:
        with pytest.raises(backup.BackupError, match="close it first"):
            backup.create(tmp_path / "x.xsbackup", _roots(tmp_path, settings), ("projects",))
    finally:
        lock.release()
    assert not (tmp_path / "x.xsbackup").exists()
    assert not list(tmp_path.glob("x.xsbackup.*.partial"))


def test_archive_inside_a_backed_up_folder_is_refused(
    tmp_path: Path, settings: EngineSettings, project_dir: Path
) -> None:
    with pytest.raises(backup.BackupError, match="inside"):
        backup.create(project_dir / "self.xsbackup", _roots(tmp_path, settings), ("projects",))


def test_existing_archive_is_not_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "x.xsbackup"
    out.write_bytes(b"keep")
    with pytest.raises(backup.BackupError, match="exists"):
        backup.create(out, _roots(tmp_path), ("projects",))
    assert out.read_bytes() == b"keep"


def test_newer_project_format_is_refused_on_restore(
    tmp_path: Path, settings: EngineSettings, project_dir: Path
) -> None:
    manifest = project_dir / "project.json"
    raw = json.loads(manifest.read_text("utf-8"))
    raw["format_version"] = 999
    manifest.write_text(json.dumps(raw), "utf-8")
    (project_dir / "project.json.bak").unlink(missing_ok=True)
    archive = tmp_path / "n.xsbackup"
    backup.create(archive, _roots(tmp_path, settings), ("projects",))
    result = backup.restore(archive, backup.Roots(tmp_path / "d", tmp_path / "p"))
    assert not result.ok and result.units[0].action == "incompatible"
    assert not (tmp_path / "p" / project_dir.name).exists()


def test_skip_regenerable_restores_with_rebuild_needed(
    tmp_path: Path, settings: EngineSettings, project_dir: Path
) -> None:
    archive = tmp_path / "s.xsbackup"
    full = tmp_path / "f.xsbackup"
    backup.create(archive, _roots(tmp_path, settings), ("projects",), skip_regenerable=True)
    backup.create(full, _roots(tmp_path, settings), ("projects",))
    assert archive.stat().st_size < full.stat().st_size
    result = backup.restore(archive, backup.Roots(tmp_path / "d", tmp_path / "p"))
    unit = result.units[0]
    assert result.ok and unit.action == "restored"
    assert unit.checks["needs_rebuild"] and unit.checks["source_issues"] == []


# --- hostile or damaged archives -----------------------------------------------------------


def _forge(path: Path, members: dict[str, bytes], manifest: dict[str, Any] | None = None) -> Path:
    def category(name: str) -> str:
        head = name.split("/")[0]
        return head if head in backup.CATEGORIES else "projects"

    files = [
        {"path": n, "category": category(n), "size": len(d), "sha256": sha(d)}
        for n, d in members.items()
    ]
    body = manifest or {
        "backup_format": 1,
        "created_at": "2026-11-04T00:00:00+00:00",
        "xsample_version": "0",
        "source_os": "test",
        "categories": ["projects"],
        "versions": {},
        "files": files,
        "total_bytes": sum(len(d) for d in members.values()),
    }
    with zipfile.ZipFile(path, "w") as zf:
        for n, d in members.items():
            zf.writestr(n, d)
        zf.writestr(backup.MANIFEST_NAME, json.dumps(body))
    return path


@pytest.mark.parametrize(
    "name",
    [
        "projects/../evil.txt",
        "projects/a/../../evil.txt",
        "/projects/a/evil.txt",
        "projects/a\\..\\evil.txt",
        "C:/Windows/evil.txt",
        "projects/a/CON",
        "projects/a/evil.txt.",
        "projects/a/file:stream",
        "unknown/a/b.txt",
    ],
)
def test_unsafe_member_names_are_rejected(tmp_path: Path, name: str) -> None:
    archive = _forge(tmp_path / "bad.xsbackup", {name: b"x"})
    checked = backup.verify(archive)
    assert not checked.ok
    with pytest.raises(backup.BackupError):
        backup.restore(archive, backup.Roots(tmp_path / "d", tmp_path / "p"))
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "d").exists()


def test_tampered_unlisted_and_newer_archives_fail(tmp_path: Path) -> None:
    good = {"projects/a/project.json": b'{"format_version": 3}'}
    archive = _forge(tmp_path / "t.xsbackup", good)
    assert backup.verify(archive).ok

    m = json.loads(zipfile.ZipFile(archive).read(backup.MANIFEST_NAME))
    m["files"][0]["sha256"] = "0" * 64
    tampered = _forge(tmp_path / "t2.xsbackup", good, m)
    assert any("SHA-256" in p for p in backup.verify(tampered).problems)

    extra = _forge(
        tmp_path / "t3.xsbackup",
        good,
        json.loads(zipfile.ZipFile(archive).read(backup.MANIFEST_NAME)),
    )
    with zipfile.ZipFile(extra, "a") as zf:
        zf.writestr("projects/a/hidden.txt", b"unlisted")
    assert any("not in the manifest" in p for p in backup.verify(extra).problems)

    m = json.loads(zipfile.ZipFile(archive).read(backup.MANIFEST_NAME))
    m["backup_format"] = 99
    newer = _forge(tmp_path / "t4.xsbackup", good, m)
    report = backup.verify(newer)
    assert not report.ok and any("newer" in p for p in report.problems)

    secret = _forge(tmp_path / "t5.xsbackup", {"projects/a/.env": b"TOKEN=1"})
    assert any("secret" in p for p in backup.verify(secret).problems)

    archive.with_name(archive.name + ".sha256").write_text("0" * 64 + " *t.xsbackup\n", "utf-8")
    report = backup.verify(archive)
    assert not report.ok and report.archive_sha256_matches is False

    (tmp_path / "junk.xsbackup").write_bytes(b"not a zip")
    assert not backup.verify(tmp_path / "junk.xsbackup").ok


def test_models_restore_rejects_files_not_matching_pins(tmp_path: Path, fake_manifest: Any) -> None:
    data = tmp_path / "data"
    (data / "models" / "fake-model").mkdir(parents=True)
    (data / "models" / "fake-model" / "fake.onnx").write_bytes(b"tampered")
    archive = tmp_path / "m.xsbackup"
    backup.create(archive, backup.Roots(data, tmp_path / "projects"), ("models",))
    result = backup.restore(archive, backup.Roots(tmp_path / "d2", tmp_path / "p2"))
    assert not result.ok and result.units[0].action == "failed"
    assert not (tmp_path / "d2" / "models" / "fake-model" / "fake.onnx").exists()


def test_assistant_config_round_trip_is_per_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".claude").mkdir(parents=True)
    (repo / "CLAUDE.md").write_text("rules", "utf-8")
    (repo / ".claude" / "settings.json").write_text("{}", "utf-8")
    (repo / ".claude" / ".credentials.json").write_text("{secret}", "utf-8")
    (repo / "README.md").write_text("tracked in Git, not part of this category", "utf-8")
    roots = backup.Roots(tmp_path / "d", tmp_path / "p", repo_dir=repo)
    archive = tmp_path / "a.xsbackup"
    backup.create(archive, roots, ("assistant-config",))
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist()) - {backup.MANIFEST_NAME}
    assert names == {"assistant-config/CLAUDE.md", "assistant-config/.claude/settings.json"}

    clone = tmp_path / "clone"
    (clone / "engine").mkdir(parents=True)  # a fresh clone already holds other files
    dest = backup.Roots(tmp_path / "d2", tmp_path / "p2", repo_dir=clone)
    result = backup.restore(archive, dest)
    assert result.ok and result.units[0].action == "restored"
    assert (clone / "CLAUDE.md").read_text("utf-8") == "rules"
    assert backup.restore(archive, dest).units[0].action == "unchanged"

    (clone / "CLAUDE.md").write_text("local edit", "utf-8")
    result = backup.restore(archive, dest)
    assert not result.ok and result.units[0].action == "conflict"
    assert (clone / "CLAUDE.md").read_text("utf-8") == "local edit"
    assert backup.restore(archive, dest, replace=True).ok
    assert (clone / "CLAUDE.md").read_text("utf-8") == "rules"
    assert len(list(clone.glob("CLAUDE.md.pre-restore-*"))) == 1
    assert not list(clone.glob(".xsrestore-*"))
