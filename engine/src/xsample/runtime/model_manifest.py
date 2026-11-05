"""Tracked manifest of approved models (ADR-0019): what to restore, from where, and how.

The manifest is data for restoration and documentation. The PINNED constants in the analysis
modules stay the trust root: `pin_problems()` reports any disagreement and the test suite
fails on it, so editing this file can never make the engine accept a different model file.
`registry.json` in the models directory is derived from the manifest on install.

Importing this module is safe in the API process (no inference runtime is imported).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from xsample.runtime.registry import (
    IntegrityError,
    ModelEntry,
    ModelRegistry,
    ModelSource,
    VerifyStatus,
    sha256_file,
)

MANIFEST_VERSION = 1
_SHA = r"^[0-9a-f]{64}$"
_ID = r"^[a-z0-9][a-z0-9._-]{2,63}$"
_FILENAME = r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}$"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class UpstreamSource(_M):
    id: str = Field(pattern=_ID)
    filename: str = Field(pattern=_FILENAME)
    url: str
    # "used": this exact URL was downloaded before; "derived": built from the upstream
    # repository path at the pinned commit and not fetched by this URL yet.
    url_status: Literal["used", "derived"]
    sha256: str = Field(pattern=_SHA)
    size_bytes: int = Field(gt=0)
    license: str = Field(min_length=1)
    approved_for_download: bool
    approved_on: str | None = None

    @field_validator("url")
    @classmethod
    def _https(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("upstream URLs must be https://")
        return value

    @field_validator("filename")
    @classmethod
    def _no_dots(cls, value: str) -> str:
        if ".." in value:
            raise ValueError("filename must not contain '..'")
        return value


class Recipe(_M):
    id: str = Field(pattern=_ID)
    python: Literal["3.11", "3.12"]
    sources: list[str] = Field(min_length=1)
    pip: list[list[str]] = Field(min_length=1)
    command: list[str] = Field(min_length=2)
    produces: list[str] = Field(min_length=1)


class ManifestModel(_M):
    id: str = Field(pattern=_ID)
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=50)
    feature: str
    required: bool
    fallback: str
    status: Literal["accepted", "experimental"]
    filename: str = Field(pattern=_FILENAME)
    sha256: str = Field(pattern=_SHA)
    size_bytes: int = Field(gt=0)
    license: str = Field(min_length=1)
    redistribution: str
    recipe: str
    runtime: str
    candidate_backends: list[Literal["cpu", "directml", "vulkan"]] = Field(min_length=1)
    backend_notes: str
    disk_bytes: int = Field(gt=0)
    est_ram_bytes: int = Field(ge=0)
    est_vram_bytes: int = Field(ge=0)

    def registry_entry(self, source_url: str | None) -> ModelEntry:
        return ModelEntry(
            id=self.id,
            name=self.name,
            version=self.version,
            source=ModelSource.LOCAL,
            source_url=source_url,
            license=self.license[:200],
            sha256=self.sha256,
            size_bytes=self.size_bytes,
            filename=self.filename,
            candidate_backends=list(self.candidate_backends),
            est_vram_bytes=self.est_vram_bytes,
            est_ram_bytes=self.est_ram_bytes,
        )


class Manifest(_M):
    manifest_version: int
    updated: str
    notes: str
    sources: list[UpstreamSource]
    recipes: list[Recipe]
    models: list[ManifestModel]

    def model(self, model_id: str) -> ManifestModel:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"unknown model id {model_id!r}")

    def source(self, source_id: str) -> UpstreamSource:
        for s in self.sources:
            if s.id == source_id:
                return s
        raise KeyError(f"unknown source id {source_id!r}")

    def recipe(self, recipe_id: str) -> Recipe:
        for r in self.recipes:
            if r.id == recipe_id:
                return r
        raise KeyError(f"unknown recipe id {recipe_id!r}")

    def structure_problems(self) -> list[str]:
        problems: list[str] = []
        for kind, ids in (
            ("model", [m.id for m in self.models]),
            ("source", [s.id for s in self.sources]),
            ("recipe", [r.id for r in self.recipes]),
        ):
            if len(ids) != len(set(ids)):
                problems.append(f"duplicate {kind} ids")
        model_ids = {m.id for m in self.models}
        source_ids = {s.id for s in self.sources}
        recipe_ids = {r.id for r in self.recipes}
        for m in self.models:
            if m.recipe not in recipe_ids:
                problems.append(f"{m.id}: unknown recipe {m.recipe}")
            if m.required:
                problems.append(f"{m.id}: required models are not supported yet (DSP fallback)")
        for r in self.recipes:
            problems += [f"{r.id}: unknown source {s}" for s in r.sources if s not in source_ids]
            problems += [f"{r.id}: unknown model {p}" for p in r.produces if p not in model_ids]
            for produced in r.produces:
                if produced in model_ids and self.model(produced).recipe != r.id:
                    problems.append(f"{r.id}: produces {produced}, whose recipe is different")
        return problems


def manifest_path() -> Path:
    return Path(str(resources.files("xsample.runtime").joinpath("model_manifest.json")))


def load_manifest(path: Path | None = None) -> Manifest:
    raw = json.loads((path or manifest_path()).read_text(encoding="utf-8"))
    manifest = Manifest.model_validate(raw)
    if manifest.manifest_version > MANIFEST_VERSION:
        raise ValueError(
            f"model manifest version {manifest.manifest_version} is newer than this engine "
            f"understands ({MANIFEST_VERSION})"
        )
    return manifest


def pinned_artifacts() -> dict[str, tuple[str, str, int]]:
    """Trust root from the analysis modules: registry id -> (filename, sha256, size)."""
    from xsample.analysis import beat_model, chord_model, tagger

    out = {
        beat_model.REGISTRY_IDS[name]: (name, *beat_model.PINNED[name])
        for name in (beat_model.FULL_FILE, beat_model.SHORT_FILE)
    }
    out[tagger.REGISTRY_ID] = (tagger.FILE, *tagger.PINNED)
    out[chord_model.REGISTRY_ID] = (chord_model.FILE, *chord_model.PINNED)
    return out


def pin_problems(manifest: Manifest) -> list[str]:
    pins = pinned_artifacts()
    problems = manifest.structure_problems()
    listed = {m.id for m in manifest.models}
    problems += [f"{i}: pinned in code but missing from the manifest" for i in pins.keys() - listed]
    for m in manifest.models:
        pin = pins.get(m.id)
        if pin is None:
            problems.append(f"{m.id}: not pinned in code (no trust root)")
        elif (m.filename, m.sha256, m.size_bytes) != pin:
            problems.append(f"{m.id}: manifest differs from the pinned filename/SHA-256/size")
    return problems


def checked_manifest(path: Path | None = None) -> Manifest:
    manifest = load_manifest(path)
    problems = pin_problems(manifest)
    if problems:
        raise IntegrityError("model manifest is inconsistent: " + "; ".join(problems))
    return manifest


@dataclass(frozen=True)
class ModelStatus:
    id: str
    status: VerifyStatus
    path: Path


def status(manifest: Manifest, models_dir: Path) -> list[ModelStatus]:
    registry = ModelRegistry(models_dir, [m.registry_entry(None) for m in manifest.models])
    out = []
    for m in manifest.models:
        entry = registry.get(m.id)
        out.append(ModelStatus(m.id, registry.verify(entry), registry.path_for(entry)))
    return out


def _source_url(manifest: Manifest, model: ManifestModel) -> str | None:
    recipe = manifest.recipe(model.recipe)
    return manifest.source(recipe.sources[0]).url if recipe.sources else None


def _write_registry(models_dir: Path, entries: list[ModelEntry], drop: set[str]) -> None:
    path = models_dir / "registry.json"
    current = json.loads(path.read_text("utf-8")) if path.exists() else {"models": []}
    replaced = {e.id for e in entries} | drop
    kept = [m for m in current.get("models", []) if m.get("id") not in replaced]
    current["models"] = [*kept, *(e.model_dump(mode="json") for e in entries)]
    models_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=models_dir, prefix="registry.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(current, handle, indent=2)
    os.replace(tmp, path)


@dataclass(frozen=True)
class InstallOutcome:
    id: str
    action: Literal["installed", "unchanged", "missing", "rejected"]
    detail: str = ""


def install_from_dir(
    manifest: Manifest, models_dir: Path, source_dir: Path, ids: list[str] | None = None
) -> list[InstallOutcome]:
    """Install manifest models found in `source_dir` (flat, or `<id>/<filename>` as in a models
    directory or backup). Files are verified against the pins before they are moved into
    place; an already-correct installation is left alone, so reruns change nothing."""
    pins = pinned_artifacts()
    wanted = [manifest.model(i) for i in ids] if ids else list(manifest.models)
    registry = ModelRegistry(models_dir, [m.registry_entry(None) for m in wanted])
    outcomes: list[InstallOutcome] = []
    installed: list[ModelEntry] = []
    for m in wanted:
        entry = m.registry_entry(_source_url(manifest, m))
        if pins.get(m.id) != (m.filename, m.sha256, m.size_bytes):
            outcomes.append(InstallOutcome(m.id, "rejected", "manifest does not match the pin"))
            continue
        if registry.verify(entry) is VerifyStatus.OK:
            outcomes.append(InstallOutcome(m.id, "unchanged"))
            installed.append(entry)
            continue
        candidates = [source_dir / m.id / m.filename, source_dir / m.filename]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            outcomes.append(InstallOutcome(m.id, "missing", f"{m.filename} not in {source_dir}"))
            continue
        try:
            registry.install_from_file(entry, found)
        except (IntegrityError, OSError) as exc:
            outcomes.append(InstallOutcome(m.id, "rejected", str(exc)))
            continue
        outcomes.append(InstallOutcome(m.id, "installed", str(found)))
        installed.append(entry)
    if installed:
        _write_registry(models_dir, installed, set())
    return outcomes


def verify_source_file(source: UpstreamSource, path: Path) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == source.size_bytes
        and sha256_file(path) == source.sha256
    )
