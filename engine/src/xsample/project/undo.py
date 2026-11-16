"""Undo and redo of project edits (ADR-0024).

An edit is undone by restoring the editable state the project had before it: its name, tracks,
clips, samples and analysis corrections. Sources, files, export records and the edit log are
never touched, so undo cannot lose audio. The stacks live in `project.json.undo` next to the
manifest (not in it: no manifest format change) and survive save and reopen. The file is
advisory: when it is missing, unreadable or belongs to another state of the project, the stacks
are empty.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from xsample.project.model import (
    AnalysisCorrections,
    Clip,
    Master,
    Project,
    Sample,
    Track,
    integrity_problems,
)

UNDO_FILE = "project.json.undo"
UNDO_VERSION = 1
MAX_STEPS = 100
# lyrics: added with sung vocals (ADR-0029); steps stored before have no lyrics and keep them.
EDITABLE = ("name", "tracks", "clips", "samples", "analysis", "master", "lyrics")
# Dragging a fader sends many small updates; they are one step.
COALESCE = frozenset({"track.update", "clip.mix", "master.update"})


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str  # the operation that was applied (history name), for display
    target: str = ""  # what it applied to, so repeated small changes can be merged
    state: dict[str, Any]  # the editable state to go back to


class UndoFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = UNDO_VERSION
    project_id: str
    revision: int  # the manifest revision these stacks belong to
    undo: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)
    redo: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)


def editable_state(p: Project) -> dict[str, Any]:
    dump = p.model_dump(mode="json")
    return {key: dump[key] for key in EDITABLE}


class StaleStep(Exception):
    """A stored state no longer fits the project (for example its source was removed)."""


_ADAPTERS: dict[str, TypeAdapter[Any]] = {
    "name": TypeAdapter(str),
    "tracks": TypeAdapter(list[Track]),
    "clips": TypeAdapter(list[Clip]),
    "samples": TypeAdapter(list[Sample]),
    "analysis": TypeAdapter(dict[str, AnalysisCorrections]),
    "master": TypeAdapter(Master),
    "lyrics": TypeAdapter(str),
}


def apply_state(p: Project, state: dict[str, Any]) -> Project:
    """A copy of `p` with the editable state replaced. Everything else, sources included, is
    the same objects' copy and is not re-read. Raises `StaleStep` when the state does not fit."""
    candidate = p.model_copy(deep=True)
    try:
        for key in EDITABLE:
            if key in state:  # a step stored by an older engine has no master or lyrics: keep them
                setattr(candidate, key, _ADAPTERS[key].validate_python(state[key]))
    except ValidationError as exc:
        raise StaleStep(str(exc.errors(include_url=False)[0]["msg"])) from exc
    problems = integrity_problems(candidate)
    if problems:
        raise StaleStep(problems[0])
    return candidate


class UndoStacks:
    """The undo and redo stacks of the open project. Not thread safe: the service's lock is."""

    def __init__(self) -> None:
        self.undo: list[Step] = []
        self.redo: list[Step] = []

    # --- persistence ------------------------------------------------------------------------

    def load(self, root: Path, project: Project) -> None:
        self.undo, self.redo = [], []
        path = root / UNDO_FILE
        try:
            data = UndoFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, ValidationError):
            return
        # Stacks written for another revision describe a project that no longer exists (a
        # restored backup, a manifest recovered from .bak, an edit by another version).
        if (
            data.version != UNDO_VERSION
            or data.project_id != project.id
            or data.revision != project.revision
        ):
            return
        self.undo, self.redo = data.undo, data.redo

    def save(self, root: Path, project: Project) -> None:
        """Best effort: a failure to write the stacks never fails the edit that was saved."""
        data = UndoFile(
            project_id=project.id, revision=project.revision, undo=self.undo, redo=self.redo
        )
        path = root / UNDO_FILE
        tmp = root / (UNDO_FILE + ".tmp")
        try:
            tmp.write_text(data.model_dump_json(), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
            path.unlink(missing_ok=True)  # never leave stacks that do not match the manifest

    # --- recording --------------------------------------------------------------------------

    def record(self, before: Project, after: Project) -> None:
        """Called after an ordinary edit was applied to `after` (not yet saved)."""
        old, new = editable_state(before), editable_state(after)
        if old == new:
            return  # nothing a user could undo (a source arrived, an export was recorded)
        label, target = "edit", ""
        if len(after.history) and (
            not before.history or after.history[-1].id != before.history[-1].id
        ):
            entry = after.history[-1]
            label = entry.operation
            target = str(entry.params.get("track") or entry.params.get("clip") or entry.operation)
        top = self.undo[-1] if self.undo else None
        merge = (
            top is not None
            and not self.redo
            and label in COALESCE
            and top.label == label
            and top.target == target != ""
        )
        if not merge:
            self.undo.append(Step(label=label, target=target, state=old))
            del self.undo[:-MAX_STEPS]
        self.redo.clear()

    # --- stepping ---------------------------------------------------------------------------

    def step(self, current: Project, direction: str) -> tuple[Project, Step]:
        """The project after one undo or redo, and the step taken. Stacks are updated by
        `commit` once the result was saved."""
        source = self.undo if direction == "undo" else self.redo
        if not source:
            raise LookupError(direction)
        step = source[-1]
        return apply_state(current, step.state), step

    def commit(self, before: Project, step: Step, direction: str) -> None:
        source, other = (self.undo, self.redo) if direction == "undo" else (self.redo, self.undo)
        source.pop()
        other.append(Step(label=step.label, target=step.target, state=editable_state(before)))
        del other[:-MAX_STEPS]

    def drop(self, direction: str) -> None:
        """Forget a step that can no longer be applied."""
        (self.undo if direction == "undo" else self.redo).pop()
