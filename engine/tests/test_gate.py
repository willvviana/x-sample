"""Gate runner: command selection, blocked-launcher handling, and exit-code fidelity.

Regression context (docs/MIGRATION.md section 9): Application Control blocked generated
launchers (`mypy.exe`, `pytest.exe`) in fresh virtual environments, and one earlier retry-on-
exit-2 idea would have hidden unrelated failures. These tests pin the rules:
the real run happens once, its exit code passes through, and a block is reported as a block.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from xsample.cli import main
from xsample.maintenance import gate
from xsample.maintenance.gate import BLOCKED_EXIT, NOT_FOUND_EXIT, RunResult

PY = "C:/venv/Scripts/python.exe"
BLOCK_TEXT = (
    "error: Failed to spawn: `mypy`\n"
    "  Caused by: An Application Control policy has blocked this file. (os error 4551)\n"
)


class Script:
    """A fake runner: answers by a predicate on argv, and records every call."""

    def __init__(self, *answers: tuple[str, RunResult]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[tuple[str, ...], bool]] = []

    def __call__(self, argv: Sequence[str], cwd: Path | None, stream: bool) -> RunResult:
        self.calls.append((tuple(argv), stream))
        joined = " ".join(argv)
        for needle, result in self.answers:
            if needle in joined:
                return result
        raise AssertionError(f"unexpected command: {joined}")


@pytest.fixture(autouse=True)
def launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate, "launcher_path", lambda tool, python: f"C:/venv/Scripts/{tool}.exe")


def test_module_form_is_preferred_when_the_probe_works() -> None:
    run = Script(("--version", RunResult(0, "mypy 1.0")), ("-m mypy", RunResult(0, "Success")))
    outcome = gate.run_tool("mypy", [], python=PY, runner=run)
    assert outcome.exit_code == 0 and outcome.via == "module"
    # One probe, then exactly one real run, both through the module.
    assert [c[0][:3] for c in run.calls] == [(PY, "-m", "mypy")] * 2
    assert run.calls[0][1] is False and run.calls[1][1] is True


def test_type_errors_are_returned_and_never_retried_with_the_launcher() -> None:
    run = Script(("--version", RunResult(0, "")), ("-m mypy", RunResult(1, "Found 2 errors")))
    outcome = gate.run_tool("mypy", [], python=PY, runner=run)
    assert outcome.exit_code == 1 and not outcome.blocked
    assert not any("mypy.exe" in " ".join(c[0]) for c in run.calls)
    assert len(run.calls) == 2


def test_a_general_exit_2_is_not_masked_by_a_fallback() -> None:
    """The unexplained run-5 failure: report it as is, do not retry another way."""
    broken = RunResult(2, 'mypy: error: Failed to find builtin module "mypy_extensions"\n')
    run = Script(("--version", RunResult(0, "")), ("-m mypy", broken))
    outcome = gate.run_tool("mypy", [], python=PY, runner=run)
    assert outcome.exit_code == 2 and not outcome.blocked
    assert len(run.calls) == 2  # probe + the one real run


def test_launcher_is_used_only_when_the_module_form_is_unavailable() -> None:
    run = Script(
        ("--version", RunResult(1, "No module named mypy")),
        ("mypy.exe", RunResult(1, "Found 1 error")),
    )
    outcome = gate.run_tool("mypy", ["--strict"], python=PY, runner=run)
    assert outcome.via == "launcher" and outcome.exit_code == 1  # the tool's own code
    assert "probe failed (exit 1)" in outcome.reason
    assert run.calls[-1][0] == ("C:/venv/Scripts/mypy.exe", "--strict")


def test_blocked_probe_is_reported_as_blocked_and_nothing_else_runs() -> None:
    run = Script(("--version", RunResult(2, BLOCK_TEXT)))
    outcome = gate.run_tool("mypy", [], python=PY, runner=run)
    assert outcome.exit_code == BLOCKED_EXIT
    assert "blocked by Application Control" in outcome.reason
    assert len(run.calls) == 1  # no launcher attempt, no real run


def test_blocked_launcher_on_the_real_run_is_reported_without_retry() -> None:
    run = Script(
        ("--version", RunResult(1, "No module named mypy")),
        ("mypy.exe", RunResult(2, BLOCK_TEXT)),
    )
    outcome = gate.run_tool("mypy", [], python=PY, runner=run)
    assert outcome.exit_code == BLOCKED_EXIT and outcome.blocked
    assert "os error 4551" in outcome.reason
    assert len(run.calls) == 2


def test_a_long_failing_log_that_mentions_the_marker_is_a_normal_failure() -> None:
    noisy = RunResult(1, "os error 4551 " + "x" * 5000, length=5014)
    run = Script(("--version", RunResult(0, "")), ("-m pytest", noisy))
    outcome = gate.run_tool("pytest", ["-q"], python=PY, runner=run)
    assert outcome.exit_code == 1 and not outcome.blocked


def test_a_successful_run_that_prints_the_marker_is_not_blocked() -> None:
    run = Script(
        ("--version", RunResult(0, "")),
        ("-m pytest", RunResult(0, "os error 4551 is logged by a test")),
    )
    assert gate.run_tool("pytest", [], python=PY, runner=run).exit_code == 0


def test_ruff_always_uses_its_launcher_and_skips_the_probe() -> None:
    run = Script(("ruff.exe", RunResult(0, "All checks passed!")))
    outcome = gate.run_tool("ruff", ["check", "."], python=PY, runner=run)
    assert outcome.via == "launcher" and outcome.exit_code == 0
    assert run.calls == [(("C:/venv/Scripts/ruff.exe", "check", "."), True)]


def test_missing_launcher_is_reported_as_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate, "launcher_path", lambda tool, python: None)
    assert gate.run_tool("ruff", [], python=PY, runner=Script()).exit_code == NOT_FOUND_EXIT
    run = Script(("--version", RunResult(1, "No module named mypy")))
    assert gate.run_tool("mypy", [], python=PY, runner=run).exit_code == NOT_FOUND_EXIT


def test_unknown_tool_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown gate tool"):
        gate.run_tool("flake8", [], python=PY, runner=Script())


# --- real processes: exit codes and classification survive the subprocess boundary ---------


def test_run_process_passes_exit_codes_and_output_through() -> None:
    res = gate.run_process([sys.executable, "-c", "print('hi'); raise SystemExit(7)"], None, False)
    assert res.returncode == 7 and "hi" in res.output


def test_a_real_process_that_prints_a_block_message_is_classified_as_blocked() -> None:
    code = f"import sys; sys.stderr.write({BLOCK_TEXT!r}); raise SystemExit(2)"
    res = gate.run_process([sys.executable, "-c", code], None, False)
    assert res.returncode == 2 and gate.is_blocked(res)


def test_a_missing_executable_is_reported_not_raised(tmp_path: Path) -> None:
    res = gate.run_process([str(tmp_path / "no-such-tool.exe")], None, False)
    assert res.returncode == NOT_FOUND_EXIT


def test_cli_gate_runs_the_real_pytest_module_and_returns_its_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["gate", "run", "pytest", "--", "--version"]) == 0
    assert "gate: pytest via module" in capsys.readouterr().err
    # A usage error from the tool itself is returned, not replaced.
    assert main(["gate", "run", "pytest", "--", "--no-such-option-xyz"]) not in (0, BLOCKED_EXIT)
