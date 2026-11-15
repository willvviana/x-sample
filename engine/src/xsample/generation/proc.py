"""Run a native tool as a child of the worker, with cancellation and line-by-line output.

The child inherits the worker's Job Object, so it is killed with the worker (engine exit,
forced cancel, timeout) and counts against the same memory limit.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path


class ChildCancelled(Exception):
    pass


class ChildFailed(Exception):
    def __init__(self, tool: str, code: int, tail: list[str]) -> None:
        self.tool, self.code, self.tail = tool, code, tail
        detail = tail[-1] if tail else "no output"
        super().__init__(f"{tool} failed (exit code {code}): {detail}")


def run_child(
    argv: Sequence[str | Path],
    *,
    cwd: Path,
    cancelled: Callable[[], bool],
    on_line: Callable[[str], None] | None = None,
) -> list[str]:
    """Run `argv`; returns the last output lines. Raises ChildCancelled or ChildFailed."""
    proc = subprocess.Popen(
        [str(a) for a in argv],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    tail: list[str] = []
    done = False
    try:
        while not done:
            if cancelled():
                raise ChildCancelled
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                done = True
            elif line:
                tail.append(line)
                del tail[:-40]
                if on_line is not None:
                    on_line(line)
        code = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            deadline = time.monotonic() + 5.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
    if code != 0:
        raise ChildFailed(Path(str(argv[0])).name, code, tail)
    return tail
