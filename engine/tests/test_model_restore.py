"""Restoring models from approved upstream sources: refusal rules, integrity, rebuild gating.

No network: downloads go through a fake opener; builds through a fake runner."""

from __future__ import annotations

import io
from pathlib import Path
from typing import IO

import pytest

from tests.maintenance_fixtures import MODEL_BYTES, SOURCE_BYTES, fake_manifest, manifest_dict
from xsample.maintenance import model_restore
from xsample.runtime import model_manifest

__all__ = ["fake_manifest"]


def opener_for(data: bytes, final_url: str = "https://example.invalid/fake.ckpt"):  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def opener(url: str) -> tuple[str, IO[bytes]]:
        calls.append(url)
        return final_url, io.BytesIO(data)

    opener.calls = calls  # type: ignore[attr-defined]
    return opener


def yes(_: object) -> bool:
    return True


def test_fetch_requires_named_ids(tmp_path: Path, fake_manifest: model_manifest.Manifest) -> None:
    with pytest.raises(ValueError, match="name the model ids"):
        model_restore.fetch(fake_manifest, [], tmp_path, yes)


def test_fetch_downloads_verifies_and_is_idempotent(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    opener = opener_for(SOURCE_BYTES)
    out = model_restore.fetch(fake_manifest, ["fake-model"], tmp_path, yes, opener)
    assert [o.action for o in out] == ["downloaded"]
    assert (tmp_path / "fake-ckpt" / "fake.ckpt").read_bytes() == SOURCE_BYTES
    out = model_restore.fetch(fake_manifest, ["fake-model"], tmp_path, yes, opener)
    assert [o.action for o in out] == ["present"]
    assert len(opener.calls) == 1


@pytest.mark.parametrize(
    ("data", "final"),
    [
        (SOURCE_BYTES[:-1] + b"X", "https://example.invalid/f"),  # wrong hash
        (SOURCE_BYTES + b"extra", "https://example.invalid/f"),  # oversized
        (SOURCE_BYTES, "http://example.invalid/f"),  # downgraded redirect
    ],
)
def test_fetch_rejects_bad_downloads(
    tmp_path: Path, fake_manifest: model_manifest.Manifest, data: bytes, final: str
) -> None:
    out = model_restore.fetch(fake_manifest, ["fake-model"], tmp_path, yes, opener_for(data, final))
    assert [o.action for o in out] == ["failed"]
    folder = tmp_path / "fake-ckpt"
    assert not any(folder.iterdir()) if folder.exists() else True  # no partial file left


def test_fetch_refuses_unapproved_or_unconfirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest_dict(approved=False)), encoding="utf-8")
    manifest = model_manifest.load_manifest(path)
    opener = opener_for(SOURCE_BYTES)
    out = model_restore.fetch(manifest, ["fake-model"], tmp_path, yes, opener)
    assert [o.action for o in out] == ["refused"]
    assert opener.calls == []

    path.write_text(json.dumps(manifest_dict(approved=True)), encoding="utf-8")
    manifest = model_manifest.load_manifest(path)
    out = model_restore.fetch(manifest, ["fake-model"], tmp_path, lambda _: False, opener)
    assert [o.action for o in out] == ["refused"]
    assert opener.calls == []


def test_default_opener_refuses_plain_http() -> None:
    from xsample.runtime.registry import DownloadNotPermittedError

    with pytest.raises(DownloadNotPermittedError):
        model_restore._https_opener("http://example.invalid/x")


def _sources(tmp_path: Path) -> Path:
    folder = tmp_path / "sources" / "fake-ckpt"
    folder.mkdir(parents=True)
    (folder / "fake.ckpt").write_bytes(SOURCE_BYTES)
    return folder.parent


def test_recipe_path_is_literal() -> None:
    values = {"python": "cache/{sandbox}/{out}/python", "out": "result"}
    assert model_restore._expand("{python}", values) == values["python"]
    with pytest.raises(ValueError, match="unresolved"):
        model_restore._expand("{unknown}", values)


def test_rebuild_without_approval_only_plans(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    calls: list[list[str]] = []
    out = model_restore.rebuild(
        fake_manifest,
        ["fake-model"],
        _sources(tmp_path),
        tmp_path / "models",
        allow_build_downloads=False,
        work_root=tmp_path,
        runner=lambda c, e: calls.append(c) or 0,  # type: ignore[func-returns-value]
    )
    assert [o.action for o in out] == ["planned"]
    assert "uv venv --python 3.12" in out[0].detail
    assert calls == []


def _fake_build(output: bytes):  # type: ignore[no-untyped-def]
    def runner(cmd: list[str], env: dict[str, str]) -> int:
        assert "PYTHONPATH" not in env
        if cmd[1].endswith("export_fake.py"):
            out_dir = Path(cmd[-1])
            out_dir.mkdir(parents=True, exist_ok=True)
            assert Path(cmd[2]).read_bytes() == SOURCE_BYTES
            (out_dir / "fake.onnx").write_bytes(output)
        return 0

    return runner


def test_rebuild_installs_only_pin_matching_output(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    sources, models = _sources(tmp_path), tmp_path / "models"
    out = model_restore.rebuild(
        fake_manifest, ["fake-model"], sources, models,
        allow_build_downloads=True, work_root=tmp_path, runner=_fake_build(b"different"),
    )  # fmt: skip
    assert [o.action for o in out] == ["not_reproducible"]
    assert not (models / "fake-model" / "fake.onnx").exists()

    out = model_restore.rebuild(
        fake_manifest, ["fake-model"], sources, models,
        allow_build_downloads=True, work_root=tmp_path, runner=_fake_build(MODEL_BYTES),
    )  # fmt: skip
    assert [o.action for o in out] == ["built"]
    assert (models / "fake-model" / "fake.onnx").read_bytes() == MODEL_BYTES
    assert not list(tmp_path.glob("xs-fake-export-*"))  # temporary build folder removed


def test_rebuild_reports_missing_sources_and_failed_commands(
    tmp_path: Path, fake_manifest: model_manifest.Manifest
) -> None:
    out = model_restore.rebuild(
        fake_manifest, ["fake-model"], tmp_path / "none", tmp_path / "models",
        allow_build_downloads=True, work_root=tmp_path,
    )  # fmt: skip
    assert out[0].action == "failed" and "sources missing" in out[0].detail
    out = model_restore.rebuild(
        fake_manifest, ["fake-model"], _sources(tmp_path), tmp_path / "models",
        allow_build_downloads=True, work_root=tmp_path, runner=lambda c, e: 1,
    )  # fmt: skip
    assert out[0].action == "failed" and "command failed" in out[0].detail


def test_real_recipes_resolve_every_placeholder(tmp_path: Path) -> None:
    manifest = model_manifest.checked_manifest()
    for recipe in manifest.recipes:
        plan = model_restore.plan(recipe, manifest, tmp_path)
        flat = " ".join(" ".join(c) for c in plan.commands)
        assert "{" not in flat.replace(str(tmp_path), "")  # every placeholder expanded
        assert plan.commands[0][:3] == ["uv", "venv", "--python"]
        tool = Path(next(a for a in plan.commands[-1] if a.endswith(".py")))
        assert tool.is_file(), tool
