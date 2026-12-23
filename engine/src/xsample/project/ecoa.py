"""Read ECOA media without starting its server or opening its private data stores."""

import hashlib
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from xsample.project.layout import SOURCE_EXTENSIONS
from xsample.project.store import ProjectError


class Entry(BaseModel):
    id: str
    kind: str
    name: str


def library(root: Path) -> Iterator[tuple[Entry, Path]]:
    root = root.resolve()
    for kind, pattern in (
        ("Sample", "samples/*/sample.*"),
        ("Recording", "recordings/*"),
        ("Song", "music/songs/*"),
    ):
        for path in sorted(root.glob(pattern), reverse=True):
            if path.suffix.lower() not in SOURCE_EXTENSIONS or not path.is_file():
                continue
            # A library may contain junctions or symlinks. Never follow them outside the layout.
            if path.resolve() != path:
                continue
            stat = path.stat()
            key = f"{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}"
            name = path.parent.name if kind == "Sample" else path.stem
            yield Entry(id=hashlib.sha256(key.encode()).hexdigest(), kind=kind, name=name), path


def stage(path: Path, dest: Path, limit: int) -> None:
    size = 0
    with path.open("rb") as source, dest.open("wb") as target:
        while block := source.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise ProjectError("ECOA file exceeds the import size limit")
            target.write(block)
    if not size:
        raise ProjectError("The ECOA file is empty")
