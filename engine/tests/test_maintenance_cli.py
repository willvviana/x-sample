"""`xsample doctor | smoke | models | backup` command behaviour and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xsample.cli import main
from xsample.maintenance import doctor, smoke


def test_models_status_on_empty_data_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "status", "--data-dir", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["status"] for r in rows} == {"missing"}
    assert main(["models", "status", "--data-dir", str(tmp_path), "--require-all"]) == 1


def test_fetch_and_rebuild_need_named_ids(tmp_path: Path) -> None:
    assert main(["models", "fetch", "--data-dir", str(tmp_path)]) == 2
    assert main(["models", "rebuild", "--data-dir", str(tmp_path)]) == 2
    # Named, but nothing fetched: fails without downloading or building anything.
    assert main(["models", "rebuild", "--data-dir", str(tmp_path), "--ids", "crema-chord"]) == 1
    assert not (tmp_path / "models").exists()


def test_fetch_without_terminal_or_yes_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xsample.maintenance import model_restore

    def no_network(url: str) -> object:
        raise AssertionError("must not download")

    monkeypatch.setattr(model_restore, "_https_opener", no_network)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["models", "fetch", "--data-dir", str(tmp_path), "--ids", "crema-chord"]) == 2


def test_backup_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "projects" / "Empty"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"format_version": 3}), "utf-8")
    archive = tmp_path / "b.xsbackup"
    base = ["--data-dir", str(tmp_path / "data"), "--projects-dir", str(tmp_path / "projects")]
    assert main(["backup", "create", str(archive), *base, "--include", "projects"]) == 0
    assert main(["backup", "verify", str(archive), "--json"]) == 0
    capsys.readouterr()
    assert main(["backup", "create", str(archive), *base]) == 1  # exists
    assert main(["backup", "create", str(tmp_path / "c.xsbackup"), *base, "--include", "nope"]) != 0
    out = tmp_path / "restored"
    # The manifest is not a valid project: restore reports the failure instead of hiding it.
    code = main(["backup", "restore", str(archive), "--projects-dir", str(out),
                 "--data-dir", str(tmp_path / "d"), "--json"])  # fmt: skip
    payload = json.loads(capsys.readouterr().out)
    assert code == 1 and payload["units"][0]["action"] == "failed"
    archive.write_bytes(b"garbage")
    assert main(["backup", "restore", str(archive), "--projects-dir", str(out)]) == 2


def test_doctor_reports_every_area(tmp_path: Path) -> None:
    checks = doctor.run(tmp_path / "data", tmp_path / "projects")
    ids = {c.id for c in checks}
    assert {"python", "tool.git", "tool.uv", "ffmpeg.version", "models.manifest"} <= ids
    assert next(c for c in checks if c.id == "models.manifest").status == "ok"
    assert not (tmp_path / "data").exists()  # read-only: nothing created


def test_smoke_against_a_real_engine_cpu() -> None:
    report = smoke.run(gpu="off")
    failed = [c for c in report.checks if c.status == "fail"]
    assert report.ok, failed
    ids = {c.id for c in report.checks}
    assert {
        "security.no_token",
        "probe.cpu",
        "audio.import",
        "analysis.tempo",
        "audio.export",
    } <= ids
