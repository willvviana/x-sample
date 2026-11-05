"""The migration scripts must return nonzero when something really failed.

Each case injects one real fault (nothing is mocked) and checks both the exit code and that
the failure happened for the intended reason, so a script that crashed for an unrelated reason
cannot satisfy the test. Data and report folders are temporary; nothing real is touched.
Windows only (the scripts are Windows PowerShell 5.1).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
POWERSHELL = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
)

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not POWERSHELL.exists(),
    reason="Windows PowerShell 5.1 scripts",
)


def run_script(name: str, args: list[str], tmp: Path, path: str | None = None) -> tuple[int, str]:
    env = dict(os.environ)
    env["XSAMPLE_DATA_DIR"] = str(tmp / "data")
    env["XSAMPLE_PROJECTS_DIR"] = str(tmp / "projects")
    if path is not None:
        env["PATH"] = path
    proc = subprocess.run(  # fixed script names and test-controlled arguments
        [
            str(POWERSHELL),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPTS / name),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=170,
        check=False,
    )
    return proc.returncode, proc.stdout + proc.stderr


def test_verify_environment_fails_when_prerequisites_are_missing(tmp_path: Path) -> None:
    windir = os.environ.get("WINDIR", r"C:\Windows")
    code, out = run_script(
        "verify-environment.ps1", ["-PrereqOnly"], tmp_path, path=f"{windir}\\System32;{windir}"
    )
    assert code == 1
    assert "[FAIL] tool.git: not found on PATH" in out


def test_restore_state_fails_on_a_corrupt_archive(tmp_path: Path) -> None:
    archive = tmp_path / "bad.xsbackup"
    archive.write_text("not a zip", encoding="utf-8")
    (tmp_path / "bad.xsbackup.sha256").write_text("0" * 64 + "  bad.xsbackup", encoding="utf-8")
    code, out = run_script("restore-state.ps1", ["-Archive", str(archive)], tmp_path)
    assert code != 0
    assert "FAILED" in out
    assert not (tmp_path / "projects").exists()  # nothing was restored


def test_backup_state_refuses_to_overwrite_an_existing_archive(tmp_path: Path) -> None:
    out_file = tmp_path / "exists.xsbackup"
    out_file.write_text("keep me", encoding="utf-8")
    code, out = run_script("backup-state.ps1", ["-Output", str(out_file)], tmp_path)
    assert code != 0
    assert "exists" in out
    assert out_file.read_text(encoding="utf-8") == "keep me"


def test_restore_models_rejects_a_file_that_does_not_match_the_pin(tmp_path: Path) -> None:
    src = tmp_path / "fromdir"
    src.mkdir()
    (src / "beat_this_small0.onnx").write_bytes(bytes(range(64)))
    code, out = run_script("restore-models.ps1", ["-FromDir", str(src)], tmp_path)
    assert code != 0
    assert "rejected" in out and "mismatch" in out
    assert not (tmp_path / "data" / "models").exists()


def test_restore_models_needs_exactly_one_mode_and_named_ids(tmp_path: Path) -> None:
    code, out = run_script("restore-models.ps1", [], tmp_path)
    assert code != 0 and "Choose exactly one" in out
    code, out = run_script("restore-models.ps1", ["-Upstream"], tmp_path)
    assert code != 0 and "Name the models with -Ids" in out


def test_verify_only_with_no_optional_models_installed_is_not_a_failure(tmp_path: Path) -> None:
    """Models are optional (the DSP analyzers cover everything), so absence alone is exit 0.

    Requiring all of them is `models status --require-all`, used by migration-acceptance.
    """
    code, out = run_script("restore-models.ps1", ["-VerifyOnly"], tmp_path)
    assert code == 0 and "missing" in out


def test_smoke_script_exits_1_and_records_the_failure_when_ffmpeg_is_missing(
    tmp_path: Path,
) -> None:
    uv = shutil.which("uv")
    assert uv, "uv is required to run the scripts"
    windir = os.environ.get("WINDIR", r"C:\Windows")
    path = os.pathsep.join(
        [
            str(Path(uv).parent),
            f"{windir}\\System32",
            windir,
            f"{windir}\\System32\\WindowsPowerShell\\v1.0",
        ]
    )
    reports = tmp_path / "reports"
    code, out = run_script(
        "run-smoke-tests.ps1",
        ["-NoModels", "-Gpu", "off", "-ReportsDir", str(reports)],
        tmp_path,
        path=path,
    )
    assert code == 1
    assert "ffmpeg was not found" in out
    summary = (reports / "smoke-summary.json").read_text(encoding="utf-8-sig")
    assert '"ok":  false' in summary or '"ok": false' in summary
