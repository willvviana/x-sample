"""Opt-in request timing for development and test runs (`xsample serve --timing-log FILE`).

Written to answer one question: when a request takes seconds, where did the time go? Each
request becomes one JSON line with its duration, the time it spent waiting for the project
lock and the time spent in a few named phases. A lock held for long is also reported on its own,
because the holder may be a job callback and not a request.

Off by default and never on in the application as shipped. Lines carry the route template
(`/api/project/sources/{source_id}`), never the path, the query, headers or bodies, so no file
name, token or project content reaches the log.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

# A hold shorter than this is ordinary work and would only add noise.
SLOW_HOLD_S = 0.25


class RequestTiming:
    """What one request spent. Shared by the event loop and the worker thread that serves it."""

    def __init__(self) -> None:
        self.lock_wait_s = 0.0
        self.spans: dict[str, float] = {}

    def add(self, name: str, seconds: float) -> None:
        self.spans[name] = self.spans.get(name, 0.0) + seconds


_current: ContextVar[RequestTiming | None] = ContextVar("xsample_request_timing", default=None)
_sink_lock = threading.Lock()
_sink: Path | None = None


def enable(path: Path) -> None:
    """Start writing lines to `path`. The previous run's file is kept once, as `.prev`."""
    global _sink
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        os.replace(path, path.with_name(path.name + ".prev"))
    path.write_text("", encoding="utf-8")
    with _sink_lock:
        _sink = path


def disable() -> None:
    global _sink
    with _sink_lock:
        _sink = None


def enabled() -> bool:
    return _sink is not None


def _write(record: dict[str, Any]) -> None:
    line = json.dumps({"t": datetime.now(UTC).isoformat(timespec="milliseconds"), **record})
    with _sink_lock:
        if _sink is None:
            return
        try:
            with _sink.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            # Diagnostics must never fail the request they describe.
            pass


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 1)


@contextmanager
def request(method: str) -> Iterator[dict[str, Any]]:
    """Time one request. The caller fills `route` and `status` into the yielded dict."""
    if _sink is None:
        yield {}
        return
    timing = RequestTiming()
    token = _current.set(timing)
    info: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        yield info
    finally:
        _current.reset(token)
        _write(
            {
                "kind": "request",
                "method": method,
                "route": info.get("route"),
                "status": info.get("status"),  # None: the request ended in an exception
                "ms": _ms(time.perf_counter() - started),
                "lock_wait_ms": _ms(timing.lock_wait_s),
                "spans_ms": {name: _ms(s) for name, s in timing.spans.items()},
            }
        )


@contextmanager
def span(name: str) -> Iterator[None]:
    """Attribute the enclosed time to `name` in the current request, if one is being timed."""
    timing = _current.get()
    if timing is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        timing.add(name, time.perf_counter() - started)


class TimedRLock:
    """A re-entrant lock that knows how long it was waited for and how long it was held."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._lock = threading.RLock()
        # Both are touched only by the thread that holds the lock.
        self._depth = 0
        self._held_since = 0.0

    def __enter__(self) -> TimedRLock:
        started = time.perf_counter()
        self._lock.acquire()
        now = time.perf_counter()
        if self._depth == 0:
            self._held_since = now
            timing = _current.get()
            if timing is not None:
                timing.lock_wait_s += now - started
        self._depth += 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._depth -= 1
        held = time.perf_counter() - self._held_since if self._depth == 0 else 0.0
        self._lock.release()
        if held >= SLOW_HOLD_S and _sink is not None:
            _write(
                {
                    "kind": "lock_hold",
                    "lock": self._name,
                    "ms": _ms(held),
                    "holder": sys._getframe(1).f_code.co_name,
                    "thread": threading.current_thread().name,
                }
            )
