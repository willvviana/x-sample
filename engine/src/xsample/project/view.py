"""What the API shows of a project: the manifest without history, plus derived status."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from xsample.project import layout
from xsample.project.integrity import stem_problem
from xsample.project.model import (
    Clip,
    Derivation,  # noqa: F401  (pydantic resolves SourceView.derived in this namespace)
    ExportRecord,
    Master,
    Project,
    Sample,
    Source,
    Track,
)


class SourceView(Source):
    status: Literal["ok", "needs_rebuild", "missing_original", "damaged"]


class UndoView(BaseModel):
    """What undo and redo would do now. Labels are operation names from the edit log."""

    can_undo: bool = False
    undo_label: str | None = None
    can_redo: bool = False
    redo_label: str | None = None


class ProjectView(BaseModel):
    path: str
    recovered_from_backup: bool
    format_version: int
    id: str
    name: str
    sample_rate: int
    created_at: str
    modified_at: str
    revision: int
    tracks: list[Track]
    clips: list[Clip]
    sources: list[SourceView]
    samples: list[Sample]
    exports: list[ExportRecord]
    length_samples: int
    issues: list[str]
    undo: UndoView = UndoView()
    lyrics: str = ""
    master: Master = Field(default_factory=Master)


def source_status(
    root: Path, source: Source
) -> Literal["ok", "needs_rebuild", "missing_original", "damaged"]:
    if not (root / source.stored_path).is_file():
        return "missing_original"
    # Opening a project only checks existence and size; the full hash is `verify_project`
    # and the check made whenever a stem is played or exported.
    if stem_problem(root, source, full=False) is not None:
        return "damaged"
    media = source.media
    if (
        media is None
        or not (root / media.path).is_file()
        or not (root / media.peaks_path).is_file()
    ):
        return "needs_rebuild"
    return "ok"


def build_view(
    root: Path, project: Project, recovered: bool, undo: UndoView | None = None
) -> ProjectView:
    sources = [SourceView(**s.model_dump(), status=source_status(root, s)) for s in project.sources]
    issues = []
    if recovered:
        issues.append("project.json was damaged; the last backup was loaded")
    for s in sources:
        if s.status == "missing_original":
            what = "separated stem" if s.derived is not None else "original file"
            issues.append(f"The {what} '{s.original_name}' is missing")
        elif s.status == "damaged":
            issues.append(
                f"The separated stem '{s.original_name}' is damaged; run the separation again"
            )
        elif s.status == "needs_rebuild":
            issues.append(f"Waveform data for '{s.original_name}' must be rebuilt")
    return ProjectView(
        path=str(root),
        recovered_from_backup=recovered,
        format_version=project.format_version,
        lyrics=project.lyrics,
        master=project.master,
        id=project.id,
        name=project.name,
        sample_rate=project.sample_rate,
        created_at=project.created_at,
        modified_at=project.modified_at,
        revision=project.revision,
        tracks=project.tracks,
        clips=project.clips,
        sources=sources,
        samples=project.samples,
        exports=project.exports,
        length_samples=max((c.timeline_end for c in project.clips), default=0),
        issues=issues,
        undo=undo or UndoView(),
    )


__all__ = ["ProjectView", "SourceView", "UndoView", "build_view", "layout"]
