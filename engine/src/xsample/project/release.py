"""Release sheets: metadata and provenance for one exported file (requirement 14, first slice).

A sheet is a JSON file next to an export. It carries what the user says about the release
(title, artist, album or single) and what the engine knows about the file: its hash, its
level, the sources it was made from, the models behind any stems and whether a model license
blocks publishing. It records facts; it is not a legal clearance and nothing is uploaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from xsample import __version__
from xsample.project.model import ExportRecord, Project
from xsample.separation.provenance import blockers_for_derived
from xsample.separation.rights import LicenseEvidence

SCHEMA = "xsample.release/1"
SUFFIX = ".release.json"
DISCLAIMER = (
    "This sheet records what X-Sample knows about the file. It is not a legal clearance. "
    "X-Sample does not check your rights to imported or recorded audio, samples, lyrics or "
    "compositions."
)
USER_CONFIRMED = (
    "The user stated that they hold the rights to all imported and recorded audio in this file. "
    "X-Sample did not verify this."
)
NOT_CONFIRMED = "Rights to imported and recorded audio were not confirmed by the user."


class ReleaseMetadata(BaseModel):
    """What the user says about the release. Nothing here is checked against any service."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    artist: str = Field(min_length=1, max_length=200)
    release_type: Literal["single", "album"] = "single"
    album: str | None = Field(default=None, min_length=1, max_length=200)
    track_number: int | None = Field(default=None, ge=1, le=999)
    track_total: int | None = Field(default=None, ge=1, le=999)
    year: int | None = Field(default=None, ge=1900, le=2100)
    genre: str | None = Field(default=None, max_length=80)
    isrc: str | None = Field(default=None, pattern=r"^[A-Z]{2}[A-Z0-9]{3}[0-9]{7}$")
    notes: str | None = Field(default=None, max_length=2000)
    rights_confirmed: bool = False

    @model_validator(mode="after")
    def _album_fields(self) -> ReleaseMetadata:
        if self.release_type == "album" and (self.album is None or self.track_number is None):
            raise ValueError("an album track needs the album name and its track number")
        if (
            self.track_number is not None
            and self.track_total is not None
            and self.track_number > self.track_total
        ):
            raise ValueError("the track number is larger than the number of tracks")
        return self


class SheetStem(BaseModel):
    stem: str
    model_id: str
    model_version: str
    test_double: bool
    clearance: str
    blockers: list[str]


class SheetSource(BaseModel):
    source_id: str
    in_project: bool  # False: removed since the export, so nothing more is known
    name: str | None = None
    origin: str | None = None
    sha256: str | None = None
    stem: SheetStem | None = None


class SheetFile(BaseModel):
    filename: str
    sha256: str  # of the file as it is on disk now
    size_bytes: int
    frames: int
    sample_rate: int
    channels: int
    duration_s: float
    format: str
    subtype: str
    exported_at: str
    peak: float | None = None  # None: exported before levels were recorded
    clipped_samples: int | None = None


class SheetPublishing(BaseModel):
    """Model-license facts only. No status here means the release is cleared."""

    status: Literal["blocked", "no_model_license_blocker", "unknown"]
    reasons: list[str]
    notes: list[str]
    rights_confirmed_by_user: bool


class SheetProject(BaseModel):
    id: str
    name: str


class ReleaseSheet(BaseModel):
    schema_id: str = Field(default=SCHEMA, alias="schema")
    created_at: str
    engine_version: str
    project: SheetProject
    metadata: ReleaseMetadata
    file: SheetFile
    contents_recorded: bool
    sources: list[SheetSource]
    publishing: SheetPublishing
    disclaimer: str = DISCLAIMER

    model_config = ConfigDict(populate_by_name=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_sheet(
    path: Path, p: Project, record: ExportRecord, meta: ReleaseMetadata
) -> ReleaseSheet:
    """The sheet for one export. `path` is the exported file; it is hashed, never changed."""
    output: dict[str, Any] = record.processing.output
    recorded = record.processing.params.get("sources")
    by_id = {s.id: s for s in p.sources}
    sources: list[SheetSource] = []
    reasons: list[str] = []
    unknown: list[str] = []
    for source_id in recorded or []:
        s = by_id.get(str(source_id))
        if s is None:
            sources.append(SheetSource(source_id=str(source_id), in_project=False))
            unknown.append(f"source {source_id} is no longer in the project")
            continue
        stem = None
        if s.derived is not None:
            blockers = blockers_for_derived(s.derived)
            stem = SheetStem(
                stem=s.derived.stem,
                model_id=s.derived.model_id,
                model_version=s.derived.model_version,
                test_double=s.derived.test_double,
                clearance=LicenseEvidence.from_json(s.derived.license).clearance.value,
                blockers=blockers,
            )
            reasons.extend(f"{s.original_name}: {b}" for b in blockers)
        sources.append(
            SheetSource(
                source_id=s.id,
                in_project=True,
                name=s.original_name,
                origin=s.origin,
                sha256=s.sha256,
                stem=stem,
            )
        )
    if recorded is None:
        unknown.append(
            "this file was exported before its contents were recorded; export it again to "
            "get a complete sheet"
        )
    status: Literal["blocked", "no_model_license_blocker", "unknown"]
    if reasons:
        status = "blocked"
    elif unknown:
        status = "unknown"
    else:
        status = "no_model_license_blocker"
    peak, clipped = output.get("peak"), output.get("clipped_samples")
    return ReleaseSheet(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        engine_version=__version__,
        project=SheetProject(id=p.id, name=p.name),
        metadata=meta,
        file=SheetFile(
            filename=record.filename,
            sha256=_sha256(path),
            size_bytes=path.stat().st_size,
            frames=record.frames,
            sample_rate=record.sample_rate,
            channels=record.channels,
            duration_s=record.frames / record.sample_rate,
            format=record.format,
            subtype=record.subtype,
            exported_at=record.created_at,
            peak=float(peak) if isinstance(peak, int | float) else None,
            clipped_samples=int(clipped) if isinstance(clipped, int) else None,
        ),
        contents_recorded=recorded is not None,
        sources=sources,
        publishing=SheetPublishing(
            status=status,
            reasons=reasons + unknown,
            notes=[USER_CONFIRMED if meta.rights_confirmed else NOT_CONFIRMED],
            rights_confirmed_by_user=meta.rights_confirmed,
        ),
    )


def sheet_path(export: Path) -> Path:
    return export.with_name(export.name + SUFFIX)


def write_sheet(export: Path, sheet: ReleaseSheet) -> Path:
    """Write the sheet next to the export, atomically. The export itself is not touched."""
    final = sheet_path(export)
    tmp = final.with_name(final.name + ".tmp")
    try:
        tmp.write_text(
            json.dumps(sheet.model_dump(mode="json", by_alias=True), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return final


def read_sheet(export: Path) -> ReleaseSheet | None:
    path = sheet_path(export)
    if not path.is_file():
        return None
    return ReleaseSheet.model_validate(json.loads(path.read_text(encoding="utf-8")))
