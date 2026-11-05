"""The tracked model manifest: consistent with the pinned trust roots, strict, idempotent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.maintenance_fixtures import MODEL_BYTES, fake_manifest, manifest_dict
from xsample.runtime import model_manifest
from xsample.runtime.registry import IntegrityError, VerifyStatus

__all__ = ["fake_manifest"]


def test_real_manifest_matches_pins() -> None:
    manifest = model_manifest.load_manifest()
    assert model_manifest.pin_problems(manifest) == []
    assert {m.id for m in manifest.models} == set(model_manifest.pinned_artifacts())
    # Every model is optional: the DSP analyzers are the fallback.
    assert not any(m.required for m in manifest.models)
    for recipe in manifest.recipes:
        for source_id in recipe.sources:
            assert manifest.source(source_id).url.startswith("https://")


def _load(tmp_path: Path, data: dict[str, object]) -> model_manifest.Manifest:
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return model_manifest.load_manifest(path)


def test_manifest_disagreeing_with_pins_is_rejected(tmp_path: Path) -> None:
    real = json.loads(model_manifest.manifest_path().read_text(encoding="utf-8"))
    real["models"][0]["sha256"] = "0" * 64
    path = tmp_path / "m.json"
    path.write_text(json.dumps(real), encoding="utf-8")
    problems = model_manifest.pin_problems(model_manifest.load_manifest(path))
    assert any("differs from the pinned" in p for p in problems)
    with pytest.raises(IntegrityError):
        model_manifest.checked_manifest(path)

    real["models"] = real["models"][1:]
    path.write_text(json.dumps(real), encoding="utf-8")
    problems = model_manifest.pin_problems(model_manifest.load_manifest(path))
    assert any("missing from the manifest" in p for p in problems)


def test_manifest_schema_is_strict(tmp_path: Path) -> None:
    data = manifest_dict()
    data["sources"][0]["url"] = "http://example.invalid/x"  # type: ignore[index]
    with pytest.raises(ValidationError):
        _load(tmp_path, data)
    data = manifest_dict()
    data["models"][0]["unexpected"] = 1  # type: ignore[index]
    with pytest.raises(ValidationError):
        _load(tmp_path, data)
    data = manifest_dict()
    data["manifest_version"] = 99
    with pytest.raises(ValueError, match="newer"):
        _load(tmp_path, data)


def test_structure_problems_are_reported(tmp_path: Path) -> None:
    data = manifest_dict()
    data["recipes"][0]["sources"] = ["nope"]  # type: ignore[index]
    data["models"][0]["required"] = True  # type: ignore[index]
    problems = _load(tmp_path, data).structure_problems()
    assert any("unknown source nope" in p for p in problems)
    assert any("required models" in p for p in problems)


def test_install_from_dir_verifies_and_is_idempotent(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    models = tmp_path / "models"
    src = tmp_path / "src"
    src.mkdir()
    (src / "fake.onnx").write_bytes(b"wrong" + MODEL_BYTES[5:])
    out = model_manifest.install_from_dir(fake_manifest, models, src)
    assert [o.action for o in out] == ["rejected"]
    assert not (models / "fake-model" / "fake.onnx").exists()

    # Other registry entries survive an install.
    models.mkdir(exist_ok=True)
    (models / "registry.json").write_text(json.dumps({"models": [{"id": "other"}]}), "utf-8")
    (src / "fake.onnx").write_bytes(MODEL_BYTES)
    out = model_manifest.install_from_dir(fake_manifest, models, src)
    assert [o.action for o in out] == ["installed"]
    registry = json.loads((models / "registry.json").read_text("utf-8"))
    assert [m["id"] for m in registry["models"]] == ["other", "fake-model"]

    out = model_manifest.install_from_dir(fake_manifest, models, src)
    assert [o.action for o in out] == ["unchanged"]
    (status,) = model_manifest.status(fake_manifest, models)
    assert status.status is VerifyStatus.OK

    (models / "fake-model" / "fake.onnx").write_bytes(MODEL_BYTES[:-1] + b"!")
    (status,) = model_manifest.status(fake_manifest, models)
    assert status.status is VerifyStatus.HASH_MISMATCH


def test_install_finds_models_directory_layout(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    src = tmp_path / "backup-models" / "fake-model"
    src.mkdir(parents=True)
    (src / "fake.onnx").write_bytes(MODEL_BYTES)
    out = model_manifest.install_from_dir(fake_manifest, tmp_path / "models", src.parent)
    assert [o.action for o in out] == ["installed"]
    out = model_manifest.install_from_dir(fake_manifest, tmp_path / "models2", tmp_path / "none")
    assert [o.action for o in out] == ["missing"]
