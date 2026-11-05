"""A self-contained model manifest with fake pins, so restore logic is tested without the real
model files (which tests must never depend on or download)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from xsample.runtime import model_manifest

MODEL_BYTES = b"fake onnx model bytes for tests" * 100
SOURCE_BYTES = b"fake upstream checkpoint" * 50


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_dict(approved: bool = True) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "updated": "2026-11-04",
        "notes": "test",
        "sources": [
            {
                "id": "fake-ckpt",
                "filename": "fake.ckpt",
                "url": "https://example.invalid/fake.ckpt",
                "url_status": "used",
                "sha256": sha(SOURCE_BYTES),
                "size_bytes": len(SOURCE_BYTES),
                "license": "MIT",
                "approved_for_download": approved,
                "approved_on": "2026-10-29" if approved else None,
            }
        ],
        "recipes": [
            {
                "id": "fake-export",
                "python": "3.12",
                "sources": ["fake-ckpt"],
                "pip": [["numpy==2.5.4"]],
                "command": ["{python}", "{tools}/export_fake.py", "{src:fake-ckpt}", "{out}"],
                "produces": ["fake-model"],
            }
        ],
        "models": [
            {
                "id": "fake-model",
                "name": "Fake model",
                "version": "1",
                "feature": "tests",
                "required": False,
                "fallback": "none",
                "status": "accepted",
                "filename": "fake.onnx",
                "sha256": sha(MODEL_BYTES),
                "size_bytes": len(MODEL_BYTES),
                "license": "MIT",
                "redistribution": "allowed",
                "recipe": "fake-export",
                "runtime": "test",
                "candidate_backends": ["cpu"],
                "backend_notes": "",
                "disk_bytes": len(MODEL_BYTES),
                "est_ram_bytes": 0,
                "est_vram_bytes": 0,
            }
        ],
    }


@pytest.fixture
def fake_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> model_manifest.Manifest:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest_dict()), encoding="utf-8")
    monkeypatch.setattr(model_manifest, "manifest_path", lambda: path)
    monkeypatch.setattr(
        model_manifest,
        "pinned_artifacts",
        lambda: {"fake-model": ("fake.onnx", sha(MODEL_BYTES), len(MODEL_BYTES))},
    )
    return model_manifest.load_manifest()
