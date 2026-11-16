"""The single open project of a running engine: lifecycle, edits, job-result application."""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

from xsample import timing
from xsample.audio.render import RenderPlan
from xsample.config import EngineSettings
from xsample.project import integrity, layout, ops, store
from xsample.project.model import (
    Clip,
    ExportRecord,
    Media,
    ProcessingRecord,
    Project,
    Source,
)
from xsample.project.store import (
    ConflictError,
    ProjectError,
    ProjectLock,
    ProjectNotFoundError,
    now_iso,
)
from xsample.project.undo import StaleStep, UndoStacks
from xsample.project.view import ProjectView, UndoView, build_view, source_status

log = logging.getLogger("xsample.project")
T = TypeVar("T")
MAX_RECENT = 20


def _placement_problem(root: Path, source: Source) -> str | None:
    """Why a source's audio cannot be put on the timeline, or None if it can."""
    status = source_status(root, source)
    if status == "missing_original":
        return "its file is missing"
    if status == "damaged":
        return "its file is damaged"
    if status == "needs_rebuild":
        return "its audio must be rebuilt first"
    if source.derived is not None:
        # A stem is verified in full (never from the memo): placement is a kept edit.
        return integrity.stem_problem(root, source, full=True, cached=False)
    return None


class NoProjectOpenError(ProjectError):
    status = 409

    def __init__(self) -> None:
        super().__init__("No project is open")


class ProjectService:
    def __init__(self, settings: EngineSettings) -> None:
        self._settings = settings
        self._lock = timing.TimedRLock("project")
        self._root: Path | None = None
        self._project: Project | None = None
        self._recovered = False
        self._file_lock: ProjectLock | None = None
        self._undo = UndoStacks()

    # --- lifecycle ------------------------------------------------------------------------

    def create(self, name: str, sample_rate: int) -> ProjectView:
        folder = store.sanitize_name(name)
        root = self._settings.projects_dir / folder
        with self._lock:
            self._ensure_closed()
            store.create_project(root, name, sample_rate)
            return self._open_locked(root)

    def open(self, path: str) -> ProjectView:
        root = Path(path).expanduser()
        with self._lock:
            if self._root is not None and root.resolve() == self._root.resolve():
                return self.view_required()
            self._ensure_closed()
            return self._open_locked(root)

    def _ensure_closed(self) -> None:
        if self._root is not None:
            raise ProjectError("Close the current project first")

    def _open_locked(self, root: Path) -> ProjectView:
        loaded = store.load_project(root)  # raises a clear error for invalid folders
        file_lock = ProjectLock(root)
        file_lock.acquire()
        try:
            layout.ensure_layout(root)
            store.clean_stale_temp_files(root)
            if loaded.recovered_from_backup:
                store.save_project(root, loaded.project)  # rewrite a good manifest
        except BaseException:
            file_lock.release()
            raise
        self._root, self._project = root.resolve(), loaded.project
        self._recovered, self._file_lock = loaded.recovered_from_backup, file_lock
        self._undo.load(self._root, loaded.project)
        self._remember(self._root, loaded.project.name)
        self._recover_separations()
        return self.view_required()

    def close(self) -> None:
        with self._lock:
            if self._root is None:
                return
            if self._file_lock is not None:
                self._file_lock.release()
            self._root = self._project = self._file_lock = None
            self._recovered = False
            self._undo = UndoStacks()

    @property
    def is_open(self) -> bool:
        return self._root is not None

    def root(self) -> Path:
        if self._root is None:
            raise NoProjectOpenError
        return self._root

    def _current(self) -> tuple[Path, Project]:
        if self._root is None or self._project is None:
            raise NoProjectOpenError
        return self._root, self._project

    def view(self) -> ProjectView | None:
        with self._lock:
            if self._root is None or self._project is None:
                return None
            undo = UndoView(
                can_undo=bool(self._undo.undo),
                undo_label=self._undo.undo[-1].label if self._undo.undo else None,
                can_redo=bool(self._undo.redo),
                redo_label=self._undo.redo[-1].label if self._undo.redo else None,
            )
            return build_view(self._root, self._project, self._recovered, undo)

    def view_required(self) -> ProjectView:
        view = self.view()
        if view is None:
            raise NoProjectOpenError
        return view

    # --- edits ------------------------------------------------------------------------------

    def edit(self, change: Callable[[Project], T]) -> T:
        """Apply `change` to a copy, validate and persist it, then swap it in (all or nothing)."""
        with self._lock:
            root, current = self._current()
            with timing.span("edit.change"):
                candidate = current.model_copy(deep=True)
                result = change(candidate)
            store.save_project(root, candidate)
            # Recorded only once the edit is on disk; the stacks follow the manifest revision.
            with timing.span("edit.undo"):
                self._undo.record(current, candidate)
                self._undo.save(root, candidate)
            self._project = candidate
            self._recovered = False
            return result

    def undo_depth(self) -> int:
        """How many changes can be undone (to tell which of them a sequence of edits made)."""
        with self._lock:
            return len(self._undo.undo)

    def undo(self) -> ProjectView:
        return self._step("undo")

    def redo(self) -> ProjectView:
        return self._step("redo")

    def _step(self, direction: str) -> ProjectView:
        """Restore the editable state before (undo) or after (redo) one edit, as a new edit.

        Sources and files are untouched. A step whose state no longer fits the project (its
        source was removed since) is refused, dropped and nothing changes."""
        with self._lock:
            root, current = self._current()
            try:
                candidate, step = self._undo.step(current, direction)
            except LookupError as exc:
                raise ProjectError(f"Nothing to {direction}") from exc
            except StaleStep as exc:
                self._undo.drop(direction)
                self._undo.save(root, current)
                done = "undone" if direction == "undo" else "redone"
                raise ConflictError(f"That step can no longer be {done}: {exc}") from exc
            ops.log(candidate, f"history.{direction}", step=step.label)
            store.save_project(root, candidate)
            self._undo.commit(current, step, direction)
            self._undo.save(root, candidate)
            self._project = candidate
            self._recovered = False
            return self.view_required()

    def save(self) -> ProjectView:
        self.edit(lambda p: None)
        return self.view_required()

    def rename(self, name: str) -> ProjectView:
        if not name.strip():
            raise ProjectError("Project name is empty")

        def change(p: Project) -> None:
            p.name = name.strip()[:120]
            ops.log(p, "project.rename", name=p.name)

        self.edit(change)
        return self.view_required()

    def read(self, fn: Callable[[Path, Project], T]) -> T:
        with self._lock:
            root, project = self._current()
            return fn(root, project)

    def place_sources(
        self, items: Sequence[tuple[str, str | None, str | None]], at: int
    ) -> list[tuple[Clip, Source]]:
        """Place whole sources (stems included) on tracks, all at `at`, in one edit.

        The files are checked first (outside the lock, since a stem is hashed in full); the edit
        re-checks that the project and each source's audio are the ones that were checked.
        """
        with self._lock:
            root, project = self._current()
            project_id = project.id
            sources: dict[str, Source] = {}
            for source_id, _track, _name in items:
                try:
                    sources[source_id] = project.source(source_id).model_copy(deep=True)
                except KeyError:
                    raise ProjectNotFoundError("Source not found") from None
        expected: dict[str, str] = {}
        with timing.span("placement.verify"):
            for source in sources.values():
                problem = _placement_problem(root, source)
                if problem is not None:
                    raise ConflictError(f"'{source.original_name}' cannot be placed: {problem}")
                assert source.media is not None
                expected[source.id] = source.media.pcm_sha256

        def change(p: Project) -> list[tuple[Clip, Source]]:
            if p.id != project_id:
                raise ConflictError("The project changed while the audio was being placed")
            return ops.place_sources(p, items, at, expected)

        return self.edit(change)

    def mix_plan(self) -> RenderPlan:
        return self.read(lambda root, p: ops.mix_plan(p, root, cached=True))  # preview

    def sample_plan(self, sample_id: str) -> RenderPlan:
        return self.read(
            lambda root, p: ops.sample_plan(p, root, sample_id, cached=True)
        )  # preview

    def source_plan(self, source_id: str) -> tuple[RenderPlan, int]:
        return self.read(lambda root, p: ops.source_plan(p, root, source_id, cached=True))

    def new_incoming_path(self, suffix: str) -> Path:
        root = self.root()
        (root / layout.INCOMING).mkdir(parents=True, exist_ok=True)
        return root / layout.INCOMING / f"{uuid.uuid4().hex}{suffix}"

    def source_for_rebuild(self, source_id: str) -> Source:
        def get(_: Path, p: Project) -> Source:
            try:
                return p.source(source_id)
            except KeyError as exc:
                raise ProjectError("Source not found") from exc

        return self.read(get)

    # --- applying finished jobs -----------------------------------------------------------------

    def _same_project(self, project_dir: str) -> bool:
        return self._root is not None and Path(project_dir).resolve() == self._root

    def apply_import(self, result: dict[str, Any], params: dict[str, Any]) -> None:
        with self._lock:
            if not self._same_project(params["project_dir"]):
                log.warning("import finished for a project that is no longer open")
                return
            media = Media(**result["media"])
            if params.get("rebuild_source_id"):
                source_id = params["rebuild_source_id"]

                def rebuild(p: Project) -> None:
                    target = p.source(source_id)
                    if target.derived is not None and media.pcm_sha256 != target.derived.pcm_sha256:
                        raise ProjectError(
                            "The stem's samples differ from what was recorded; "
                            "run the separation again"
                        )
                    target.media = media
                    ops.log(p, "source.rebuild", source=source_id)

                self.edit(rebuild)
                return
            source = Source(
                **result["source"],
                imported_at=now_iso(),
                media=media,
                generation=params.get("generation"),
            )
            replaced = params.get("replace_source_id")
            if replaced:
                self.edit(
                    lambda p: ops.replace_source_in_clips(
                        p, source, str(replaced), params.get("track_name")
                    )
                )
                return
            self.edit(
                lambda p: ops.add_imported_source(
                    p, source, int(params.get("place_at") or 0), params.get("track_name")
                )
            )

    def set_lyrics(self, text: str) -> ProjectView:
        def change(p: Project) -> None:
            p.lyrics = text
            ops.log(p, "lyrics.edit", characters=len(text))

        self.edit(change)
        return self.view_required()

    # --- separated stems (ADR-0020) ---------------------------------------------------------------

    def apply_separation(self, result: dict[str, Any], params: dict[str, Any]) -> Any:
        """Promote the staged stems of a finished `separate_audio` job into the open project.

        Closed or different project: the staged stems are discarded and nothing else changes.
        Nothing is added unless every stem verifies. Safe to repeat and to run concurrently.
        """
        from xsample.separation import job as sep_job
        from xsample.separation import promote
        from xsample.separation.disk import require_free

        run_id = str(params["run_id"])
        project_dir = Path(params["project_dir"])
        report = promote.PromotionReport(run_id)
        ids = ["src_" + str(e["provenance_key"])[:12] for e in result["stems"]]

        def discard(why: str) -> promote.PromotionReport:
            log.warning("separation %s discarded: %s", run_id, why)
            sep_job.cleanup(project_dir, run_id)  # only this run's validated staging folder
            report.discarded = True
            return report

        def all_present(root: Path, project: Project) -> bool:
            have = {s.id: s for s in project.sources}
            return all(
                i in have and integrity.stem_problem(root, have[i], full=False) is None for i in ids
            )

        with self._lock:
            if not self._same_project(params["project_dir"]):
                return discard("the project is no longer open")
            root, project = self._current()
            project_id, rate = project.id, project.sample_rate
            try:
                parent = project.source(params["source_id"])
            except KeyError:
                discard("the source was removed")
                raise promote.PromotionError("The audio this was separated from is gone") from None
            if parent.media is None or parent.media.pcm_sha256 != params["media_sha256"]:
                discard("the source audio changed")
                raise promote.PromotionError("The audio changed while it was being separated")
            if all_present(root, project):
                report.existing = ids
                sep_job.cleanup(root, run_id)
                return report
            parent_name = parent.original_name

        try:
            staged = promote.verify_staged(root, result, rate)  # reads files, no project lock
        except promote.PromotionError:
            with self._lock:
                if (
                    self._root == root
                    and self._project is not None
                    and all_present(root, self._project)
                ):
                    report.existing = ids  # another promotion of the same stems won the race
                    sep_job.cleanup(root, run_id)
                    return report
            sep_job.cleanup(root, run_id)
            raise

        touched = False
        try:
            with self._lock:
                if not self._same_project(params["project_dir"]) or self._project is None:
                    return discard("the project closed while the stems were checked")
                if self._project.id != project_id:
                    return discard("a different project was opened")
                root, project = self._current()
                have = {s.id: s for s in project.sources}
                in_project = {i for i in ids if i in have}
                damaged = {
                    i for i in in_project if integrity.stem_problem(root, have[i], full=True)
                }
                peaks_bytes = sum(
                    s.staged_peaks.stat().st_size for s in staged if s.staged_peaks is not None
                )
                manifest_bytes = (root / layout.MANIFEST).stat().st_size
                require_free(
                    root, peaks_bytes + 4 * manifest_bytes, "adding the stems to the project"
                )
                touched = True
                _placed, adopted, repaired = promote.place_files(
                    staged, damaged=damaged, in_project=in_project, rate=rate
                )
                new = [
                    s
                    for s in promote.make_sources(staged, result, params, parent_name, rate)
                    if s.id not in in_project
                ]
                if new:
                    run = {
                        "run_id": run_id,
                        "parent": params["source_id"],
                        "model": result["model"]["id"],
                        "test_double": bool(result["test_double"]),
                    }
                    self.edit(lambda p: ops.add_separated_sources(p, new, run))
                report.added = [s.id for s in new]
                report.existing = sorted(in_project - damaged)
                report.repaired = sorted(repaired)
                report.adopted = sorted(adopted)
                sep_job.cleanup(root, run_id)
                return report
        except BaseException:
            if not touched:
                sep_job.cleanup(project_dir, run_id)  # nothing was placed: drop the staged stems
            raise

    def remove_stem(self, source_id: str) -> None:
        """Remove a separated stem from the project. Refused while anything uses it."""
        self.edit(lambda p: ops.remove_separated_source(p, source_id))

    def _recover_separations(self) -> None:
        """Finish promotions that were interrupted after files were placed and before the edit.

        Only runs whose files already sit in `sources/` are completed; other leftovers belong
        to the staging sweep. Never prevents a project from opening.
        """
        from xsample.separation import job as sep_job
        from xsample.separation import promote

        try:
            root = self.root()
            base = sep_job.staging_root(root)
            if not base.is_dir():
                return
            for child in sorted(base.iterdir()):
                if not sep_job.RUN_ID.fullmatch(child.name) or not child.is_dir():
                    continue
                if child.is_symlink() or child.is_junction():
                    continue
                marker = child / sep_job.ACTIVE_MARKER
                try:
                    if marker.exists():
                        marker.unlink()  # refused while a live worker holds it
                except OSError:
                    continue
                result = promote.load_staged_result(root, child.name)
                if result is None or not result.get("stems"):
                    continue
                if not any(promote.dest_paths(root, e)[0].is_file() for e in result["stems"]):
                    continue
                params = {
                    "project_dir": str(root),
                    "run_id": child.name,
                    "source_id": result["source_id"],
                    "media_sha256": result["stems"][0]["provenance"]["parent_pcm_sha256"],
                }
                self.apply_separation(result, params)
        except Exception:
            log.warning("could not recover interrupted separations", exc_info=True)

    def apply_export(self, result: dict[str, Any], params: dict[str, Any]) -> None:
        with self._lock:
            if not self._same_project(params["project_dir"]):
                return
            record = ExportRecord(
                id=store.new_id("exp"),
                filename=result["filename"],
                kind=params["kind"],
                format=result["format"],
                subtype=result["subtype"],
                frames=result["frames"],
                sample_rate=result["sample_rate"],
                channels=result["channels"],
                size_bytes=result["size_bytes"],
                created_at=now_iso(),
                processing=ProcessingRecord(**result["processing"]),
            )

            def add(p: Project) -> None:
                p.exports.append(record)
                ops.log(p, "export", file=record.filename, kind=record.kind)

            self.edit(add)

    def export_path(self, filename: str) -> Path:
        root = self.root()
        if Path(filename).name != filename or filename.startswith("."):
            raise ProjectNotFoundError("Export not found")
        path = root / layout.EXPORTS / filename
        known = self.read(lambda _r, p: {e.filename for e in p.exports})
        if filename not in known or not path.is_file():
            raise ProjectNotFoundError("Export not found")
        return path

    # --- project discovery ----------------------------------------------------------------------

    def _recent_file(self) -> Path:
        return self._settings.data_dir / "recent_projects.json"

    def _remember(self, root: Path, name: str) -> None:
        try:
            entries = [e for e in self._read_recent() if e["path"] != str(root)]
            entries.insert(0, {"path": str(root), "name": name, "opened_at": now_iso()})
            self._recent_file().parent.mkdir(parents=True, exist_ok=True)
            self._recent_file().write_text(
                json.dumps(entries[:MAX_RECENT], indent=2), encoding="utf-8"
            )
        except OSError:
            log.warning("could not update the recent projects list", exc_info=True)

    def _read_recent(self) -> list[dict[str, str]]:
        try:
            data = json.loads(self._recent_file().read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return [e for e in data if isinstance(e, dict) and isinstance(e.get("path"), str)]

    def list_projects(self) -> dict[str, Any]:
        # One entry per folder: the recent list and the folder scan can spell a path differently
        # (relative or absolute, letter case), so they are compared resolved.
        def key(path: Path) -> str:
            return os.path.normcase(str(path.resolve()))

        found: dict[str, dict[str, Any]] = {}
        for entry in self._read_recent():
            path = Path(entry["path"])
            if (path / layout.MANIFEST).is_file() or (path / layout.BACKUP).is_file():
                found[key(path)] = {
                    "name": entry.get("name") or path.name,
                    "path": str(path),
                    "last_opened": entry.get("opened_at"),
                }
        folder = self._settings.projects_dir
        if folder.is_dir():
            for child in sorted(folder.iterdir()):
                if (
                    child.is_dir()
                    and (child / layout.MANIFEST).is_file()
                    and key(child) not in found
                ):
                    found[key(child)] = {
                        "name": child.name,
                        "path": str(child),
                        "last_opened": None,
                    }
        return {"projects_dir": str(folder), "projects": list(found.values())}
