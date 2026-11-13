"""Opt-in request timing (xsample.timing): off by default, and when on it says where a slow
request spent its time without recording paths, queries or tokens."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import BASE_URL
from xsample import timing
from xsample.api.app import create_app
from xsample.config import EngineSettings


@pytest.fixture(autouse=True)
def _off_afterwards() -> Iterator[None]:
    yield
    timing.disable()


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_nothing_is_written_unless_asked(
    client: TestClient, auth: dict[str, str], settings: EngineSettings
) -> None:
    assert settings.timing_log is None
    assert client.get("/api/system", headers=auth).status_code == 200
    assert not timing.enabled()
    with timing.span("ignored"), timing.TimedRLock("x"):
        pass  # usable with no request and no log


def test_a_request_is_one_line_with_the_route_template_and_no_secrets(
    settings: EngineSettings, auth: dict[str, str], tmp_path: Path
) -> None:
    log = tmp_path / "logs" / "timing.jsonl"
    app = create_app(dataclasses.replace(settings, timing_log=log))
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get("/api/jobs/not-a-job?marker=query-text", headers=auth).status_code == 404
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/system").status_code == 401  # refused by the guard, still timed
    records = [r for r in lines(log) if r["kind"] == "request"]
    assert [(r["method"], r["route"], r["status"]) for r in records] == [
        ("GET", "/api/jobs/{job_id}", 404),
        ("GET", "/api/health", 200),
        ("GET", "/api/system", 401),
    ]
    assert all(r["ms"] >= 0 and r["lock_wait_ms"] == 0 for r in records)
    text = log.read_text(encoding="utf-8")
    assert "not-a-job" not in text and "query-text" not in text
    assert settings.token not in text


def test_lock_wait_phases_and_a_long_hold_are_attributed(tmp_path: Path) -> None:
    log = tmp_path / "timing.jsonl"
    timing.enable(log)
    lock = timing.TimedRLock("project")
    holding = threading.Event()

    def holder() -> None:
        with lock, lock:  # re-entrant: one hold, measured from the outer acquisition
            holding.set()
            time.sleep(timing.SLOW_HOLD_S + 0.1)

    thread = threading.Thread(target=holder, name="holder-thread")
    thread.start()
    holding.wait(5)
    with timing.request("POST") as info:
        with lock, timing.span("phase"):
            time.sleep(0.02)
        with timing.span("phase"):
            pass
        info["route"], info["status"] = "/api/x", 200
    thread.join()
    by_kind = {r["kind"]: r for r in lines(log)}
    request = by_kind["request"]
    assert request["lock_wait_ms"] >= 200  # it waited for the holder
    assert 15 <= request["spans_ms"]["phase"] < 200  # the phase itself was short
    assert request["ms"] >= request["lock_wait_ms"]
    hold = by_kind["lock_hold"]
    assert hold["lock"] == "project" and hold["holder"] == "holder"
    assert hold["thread"] == "holder-thread" and hold["ms"] >= timing.SLOW_HOLD_S * 1000


def test_the_previous_log_is_kept_once(tmp_path: Path) -> None:
    log = tmp_path / "timing.jsonl"
    log.write_text("earlier run\n", encoding="utf-8")
    timing.enable(log)
    assert log.read_text(encoding="utf-8") == ""
    assert (tmp_path / "timing.jsonl.prev").read_text(encoding="utf-8") == "earlier run\n"
