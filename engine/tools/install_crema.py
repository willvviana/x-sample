r"""Install the CREMA chord model ONNX export (chord_model) into the local model store.

    uv run python tools/install_crema.py <dir with crema_chord.onnx>

The file is verified against the size and SHA-256 pinned in xsample.analysis.chord_model and
copied atomically to %LOCALAPPDATA%\X-Sample\models\crema-chord\;
registry.json gets a matching entry (with the license). Nothing is downloaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from xsample.analysis import chord_model
from xsample.config import default_data_dir
from xsample.runtime.registry import ModelEntry, ModelRegistry, ModelSource

MiB = 1024**2


def entry() -> ModelEntry:
    sha, size = chord_model.PINNED
    return ModelEntry(
        id=chord_model.REGISTRY_ID,
        name=chord_model.DISPLAY_NAME,
        version="d46b867",
        source=ModelSource.LOCAL,
        source_url=chord_model.SOURCE_URL,
        license=chord_model.LICENSE[:200],
        sha256=sha,
        size_bytes=size,
        filename=chord_model.FILE,
        candidate_backends=["cpu"],
        est_vram_bytes=0,
        est_ram_bytes=150 * MiB,
    )


def main() -> None:
    source = Path(sys.argv[1])
    models_dir = default_data_dir() / "models"
    new = entry()
    target = ModelRegistry(models_dir, [new]).install_from_file(new, source / new.filename)
    print("installed", target)
    path = models_dir / "registry.json"
    current = json.loads(path.read_text("utf-8")) if path.exists() else {"models": []}
    kept = [m for m in current.get("models", []) if m.get("id") != new.id]
    current["models"] = [*kept, new.model_dump(mode="json")]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2), "utf-8")
    tmp.replace(path)
    print("installed:", chord_model.installed(models_dir))


if __name__ == "__main__":
    main()
