"""Research-only separation outputs: where they live and how the editor recognises them.

Stems made by a research-only model (owner waiver `research_eval`, no publishing rights) are
written by `tools/research_separation.py` into `<data dir>/research/<run>/`. They never enter
a project. Every output file is also recorded here by SHA-256, and the import step refuses a
file on that list, so a research stem cannot be brought into the editor (and from there into
an export or a release) by accident.

The list only knows the exact files that were written. A file that was re-encoded or edited
elsewhere is not recognised: this is a guard against mistakes, not an enforcement mechanism.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from xsample.config import default_data_dir

RESEARCH_DIR = "research"
LEDGER_NAME = "ledger.jsonl"
NOTICE = (
    "RESEARCH ONLY. Made with a model whose weights and training data are not cleared "
    "(owner decision: local research evaluation only). Do not publish, distribute, sell or "
    "use this audio in a release, and do not import it into an X-Sample project."
)
_CHUNK = 1 << 20


def research_root(data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / RESEARCH_DIR


def ledger_path(data_dir: Path | None = None) -> Path:
    return research_root(data_dir) / LEDGER_NAME


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def record_outputs(
    files: Iterable[Path], *, model_identity: str, run: str, data_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Append one line per file to the ledger and return the entries."""
    entries = [
        {"sha256": file_sha256(f), "file": f.name, "run": run, "model": model_identity}
        for f in files
    ]
    path = ledger_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    return entries


def lookup(sha256: str, data_dir: Path | None = None) -> dict[str, Any] | None:
    """The ledger entry for a file hash, or None. A damaged line is skipped, not fatal."""
    path = ledger_path(data_dir)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get("sha256") == sha256:
                return entry
    return None
