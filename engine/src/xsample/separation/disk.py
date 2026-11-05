"""Free-space checks that fail before a long write starts, with a safety margin."""

from __future__ import annotations

import shutil
from pathlib import Path

from xsample.audio.errors import AudioError

MARGIN_FRACTION = 0.10
MARGIN_MIN_BYTES = 256 * 1024**2
MiB = 1024**2


def free_bytes(path: Path) -> int:
    return int(shutil.disk_usage(path).free)


def require_free(path: Path, needed: int, what: str) -> None:
    """Raise a clear error unless `needed` bytes plus a margin are free on `path`'s volume."""
    margin = max(MARGIN_MIN_BYTES, int(needed * MARGIN_FRACTION))
    required = needed + margin
    available = free_bytes(path)
    if available < required:
        raise AudioError(
            f"Not enough disk space for {what}: {required / MiB:.0f} MiB needed "
            f"({needed / MiB:.0f} MiB plus a safety margin), {available / MiB:.0f} MiB free"
        )
