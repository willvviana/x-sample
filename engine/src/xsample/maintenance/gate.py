"""Run a test-gate tool (pytest, mypy, ruff) the way the migration scripts need.

Why this exists: on the reference machine Windows Application Control has intermittently
blocked console-script launchers generated at install time (`pytest.exe`, `mypy.exe`,
`xsample.exe`; "os error 4551") in fresh virtual environments. `python -m <tool>` involves no
generated executable, so it is preferred where it works.

Rules that keep this honest (tests in `tests/test_gate.py`):
- The command is chosen *before* the real run, from a cheap capability probe. The real run
  executes exactly once, and its exit code passes through unchanged. A genuine type error or
  test failure is never retried, and a general failure is never turned into a fallback.
- A blocked launcher is reported as blocked (exit 126) with the reason, not retried and not
  hidden.
- Tools without a `python -m` form (ruff) always use their launcher.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

BLOCKED_EXIT = 126  # shell convention: found but could not be executed
NOT_FOUND_EXIT = 127
BLOCK_MARKERS = ("os error 4551", "application control policy has blocked")
# A spawn failure prints a couple of lines. Longer output that merely mentions the marker
# (for example a test that logs it) is a normal failure, not a blocked launcher.
BLOCK_MAX_OUTPUT = 2000
TAIL_CHARS = 4000

# Tools with a `python -m` form that is checked by a probe; the value is the probe flag.
MODULE_TOOLS: dict[str, str] = {"pytest": "--version", "mypy": "--version"}
LAUNCHER_ONLY = frozenset({"ruff"})


@dataclass(frozen=True)
class RunResult:
    returncode: int
    output: str  # merged stdout/stderr (the tail, plus the total length in `length`)
    length: int = 0


Runner = Callable[[Sequence[str], Path | None, bool], RunResult]


@dataclass(frozen=True)
class Choice:
    argv: tuple[str, ...]
    via: Literal["module", "launcher"]
    reason: str


@dataclass(frozen=True)
class GateOutcome:
    exit_code: int
    via: str
    reason: str
    blocked: bool = False


def is_blocked(result: RunResult) -> bool:
    """True when a *failed* run looks like an Application Control spawn failure."""
    if result.returncode == 0:
        return False
    text = result.output.lower()
    size = result.length or len(result.output)
    return size <= BLOCK_MAX_OUTPUT and any(m in text for m in BLOCK_MARKERS)


def launcher_path(tool: str, python: str) -> str | None:
    """The tool's launcher next to the interpreter (the virtual environment's Scripts)."""
    return shutil.which(tool, path=str(Path(python).parent))


def run_process(argv: Sequence[str], cwd: Path | None = None, stream: bool = True) -> RunResult:
    """Run `argv`, optionally echoing output live, and keep a bounded tail for classification."""
    try:
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        # Windows can refuse to start a blocked executable before any output exists.
        return RunResult(
            NOT_FOUND_EXIT if isinstance(exc, FileNotFoundError) else BLOCKED_EXIT, str(exc)
        )
    out: IO[str] | None = proc.stdout
    tail = ""
    length = 0
    if out is not None:
        for line in out:
            length += len(line)
            tail = (tail + line)[-TAIL_CHARS:]
            if stream:
                sys.stdout.write(line)
                sys.stdout.flush()
    return RunResult(proc.wait(), tail, length)


def choose(tool: str, python: str, runner: Runner, cwd: Path | None) -> Choice | GateOutcome:
    """Pick the command for `tool`, or return a final outcome when nothing can run."""
    if tool in LAUNCHER_ONLY:
        launcher = launcher_path(tool, python)
        if launcher is None:
            return GateOutcome(NOT_FOUND_EXIT, "launcher", f"{tool} launcher not found")
        return Choice((launcher,), "launcher", f"{tool} has no python -m form")
    if tool not in MODULE_TOOLS:
        raise ValueError(f"unknown gate tool: {tool}")

    probe = runner([python, "-m", tool, MODULE_TOOLS[tool]], cwd, False)
    if probe.returncode == 0:
        return Choice((python, "-m", tool), "module", "python -m probe succeeded")
    if is_blocked(probe):
        return GateOutcome(
            BLOCKED_EXIT, "module", f"python -m {tool} is blocked by Application Control"
        )
    launcher = launcher_path(tool, python)
    reason = f"python -m {tool} probe failed (exit {probe.returncode})"
    if launcher is None:
        return GateOutcome(NOT_FOUND_EXIT, "module", f"{reason} and no {tool} launcher exists")
    return Choice((launcher,), "launcher", reason)


def run_tool(
    tool: str,
    args: Sequence[str],
    *,
    python: str = sys.executable,
    cwd: Path | None = None,
    runner: Runner = run_process,
) -> GateOutcome:
    """Run `tool args...` once and report its exit code (126 when the launcher is blocked)."""
    choice = choose(tool, python, runner, cwd)
    if isinstance(choice, GateOutcome):
        return choice
    result = runner([*choice.argv, *args], cwd, True)
    if is_blocked(result):
        return GateOutcome(
            BLOCKED_EXIT,
            choice.via,
            f"{tool} was blocked by Application Control (os error 4551). Allow the file or "
            "run the tool through python -m; the failure is not retried or ignored.",
            blocked=True,
        )
    return GateOutcome(result.returncode, choice.via, choice.reason)
