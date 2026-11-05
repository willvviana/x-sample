"""Use-time integrity of stored stems: consumers fail clearly instead of playing wrong audio.

A separated stem is an immutable file whose SHA-256 is in the manifest. Existence and size are
checked on every use. The full hash is computed:

* every time for anything that produces a result the user keeps (exports, `verify_project`);
* for previews, at most once per (path, size, modification time) and at most `MEMO_TTL_S`
  seconds, so scrubbing and replaying do not re-read hundreds of megabytes.

Limit, stated plainly: the memo cannot see a change that keeps the size and restores the
modification time (a deliberate edit with `os.utime`) made within `MEMO_TTL_S` of the last full
hash. A preview in that window could play the altered samples; the next export, verification or
expiry of the memo catches it. A file changed between the check and the read is not detected
either; the files are read-only and project-private, and exports re-hash right before use.
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

from xsample.project import layout
from xsample.project.model import Source
from xsample.project.store import ProjectError

_CHUNK = 1 << 20
_lock = threading.Lock()
MEMO_TTL_S = 30.0
_verified: dict[tuple[str, int, int], tuple[bool, float]] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def stem_problem(
    root: Path, source: Source, *, full: bool = True, cached: bool = False
) -> str | None:
    """Why this stem's file cannot be trusted (`missing`, `damaged`), or None if it can.

    `cached` allows a recent full-hash result to be reused (previews only)."""
    if source.derived is None:
        return None
    path = layout.resolve_inside(root, source.stored_path)
    try:
        stat = path.stat()
    except OSError:
        return "missing"
    if not path.is_file():
        return "missing"
    if stat.st_size != source.size_bytes:
        return "damaged (its size changed)"
    if not full:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    now = time.monotonic()
    known: bool | None = None
    if cached:
        with _lock:
            hit = _verified.get(key)
        if hit is not None and now - hit[1] < MEMO_TTL_S:
            known = hit[0]
    if known is None:
        try:
            known = _sha256(path) == source.sha256
        except OSError:
            return "missing"
        with _lock:
            if len(_verified) > 4096:
                _verified.clear()
            _verified[key] = (known, time.monotonic())
    return None if known else "damaged (its content no longer matches its checksum)"


def ensure_intact(root: Path, source: Source, *, cached: bool = False) -> None:
    problem = stem_problem(root, source, cached=cached)
    if problem is not None:
        raise ProjectError(
            f"The separated stem '{source.original_name}' is {problem}. "
            "Run the separation again to restore it, or remove the stem."
        )
