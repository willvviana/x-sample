"""Project, audio and recording routes (Phase 1). All require the API token."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import soundfile as sf
from fastapi import APIRouter, Body, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from xsample.api import schemas
from xsample.audio.peaks import SCALE, Pyramid, read_columns
from xsample.audio.render import render_preview
from xsample.project import ecoa, layout, ops, release
from xsample.project.model import Project
from xsample.project.store import ProjectError, ProjectNotFoundError
from xsample.project.view import ProjectView
from xsample.separation.provenance import blockers_for_derived

if TYPE_CHECKING:
    from xsample.api.app import EngineState

BUSY_KINDS = {
    "import_audio",
    "export_audio",
    "record_audio",
    "verify_project",
    "analyze_audio",
    "generate_audio",
}
_MEDIA_TYPES = {".wav": "audio/wav", ".flac": "audio/flac"}


class _PeakCache:
    """Small LRU of loaded pyramids keyed by (path, mtime, size); they are a few MB at most."""

    def __init__(self, capacity: int = 8) -> None:
        self._items: OrderedDict[tuple[str, int, int], Pyramid] = OrderedDict()
        self._capacity = capacity
        self._lock = threading.Lock()

    def get(self, path: Path) -> Pyramid:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        pyramid = Pyramid.load(path)
        with self._lock:
            self._items[key] = pyramid
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)
        return pyramid


def build_router(state: EngineState) -> APIRouter:
    api = APIRouter()
    svc = state.project
    settings = state.settings
    peak_cache = _PeakCache()

    def ensure_idle() -> None:
        busy = state.jobs.active(BUSY_KINDS)
        if busy:
            raise ProjectError(
                f"{len(busy)} audio job(s) are still running; wait for them or cancel them first"
            )

    # --- projects ---------------------------------------------------------------------------

    @api.get("/projects", response_model=schemas.ProjectList, tags=["projects"])
    def list_projects() -> dict[str, Any]:
        return svc.list_projects()

    @api.post("/projects", response_model=ProjectView, tags=["projects"])
    def create_project(req: schemas.ProjectCreate) -> ProjectView:
        ensure_idle()
        return svc.create(req.name, req.sample_rate)

    @api.post("/projects/open", response_model=ProjectView, tags=["projects"])
    def open_project(req: schemas.ProjectOpen) -> ProjectView:
        ensure_idle()
        return svc.open(req.path)

    @api.get("/project", response_model=ProjectView | None, tags=["projects"])
    def current_project() -> ProjectView | None:
        return svc.view()

    @api.post("/project/close", status_code=204, tags=["projects"])
    def close_project() -> Response:
        ensure_idle()
        svc.close()
        return Response(status_code=204)

    @api.post("/project/save", response_model=ProjectView, tags=["projects"])
    def save_project() -> ProjectView:
        return svc.save()

    @api.post("/project/undo", response_model=ProjectView, tags=["editing"])
    def undo() -> ProjectView:
        return svc.undo()

    @api.post("/project/redo", response_model=ProjectView, tags=["editing"])
    def redo() -> ProjectView:
        return svc.redo()

    @api.patch("/project", response_model=ProjectView, tags=["projects"])
    def rename_project(req: schemas.ProjectPatch) -> ProjectView:
        return svc.rename(req.name)

    @api.post("/project/verify", response_model=schemas.JobOut, status_code=202, tags=["projects"])
    def verify_project() -> dict[str, Any]:
        root = svc.root()
        sources = svc.read(lambda _r, p: [s.model_dump() for s in p.sources])
        return state.jobs.submit(
            "verify_project", {"project_dir": str(root), "sources": sources}
        ).snapshot()

    # --- tracks, clips, samples -------------------------------------------------------------

    @api.post("/project/tracks", response_model=ProjectView, tags=["editing"])
    def add_track(req: schemas.TrackCreate) -> ProjectView:
        svc.edit(lambda p: ops.add_track(p, req.name))
        return svc.view_required()

    @api.patch("/project/tracks/{track_id}", response_model=ProjectView, tags=["editing"])
    def patch_track(track_id: str, req: schemas.TrackPatch) -> ProjectView:
        svc.edit(
            lambda p: ops.update_track(
                p, track_id, req.name, req.muted, req.solo, req.gain, req.pan, req.effects
            )
        )
        return svc.view_required()

    @api.delete("/project/tracks/{track_id}", response_model=ProjectView, tags=["editing"])
    def delete_track(track_id: str) -> ProjectView:
        svc.edit(lambda p: ops.remove_track(p, track_id))
        return svc.view_required()

    @api.patch("/project/master", response_model=ProjectView, tags=["editing"])
    def patch_master(req: schemas.MasterPatch) -> ProjectView:
        svc.edit(lambda p: ops.set_master(p, req.gain))
        return svc.view_required()

    @api.patch("/project/clips/{clip_id}/mix", response_model=ProjectView, tags=["editing"])
    def mix_clip(clip_id: str, req: schemas.ClipMixPatch) -> ProjectView:
        svc.edit(lambda p: ops.mix_clip(p, clip_id, req.gain, req.fade_in, req.fade_out))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/trim", response_model=ProjectView, tags=["editing"])
    def trim_clip(clip_id: str, req: schemas.TrimRequest) -> ProjectView:
        svc.edit(lambda p: ops.trim_clip(p, clip_id, req.start, req.end, req.linked))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/reset-trim", response_model=ProjectView, tags=["editing"])
    def reset_trim(clip_id: str, req: schemas.ResetTrimRequest | None = None) -> ProjectView:
        linked = req.linked if req is not None else True
        svc.edit(lambda p: ops.reset_trim(p, clip_id, linked))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/move", response_model=ProjectView, tags=["editing"])
    def move_clip(clip_id: str, req: schemas.MoveRequest) -> ProjectView:
        svc.edit(lambda p: ops.move_clip(p, clip_id, req.timeline_start, req.linked, req.track_id))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/duplicate", response_model=ProjectView, tags=["editing"])
    def duplicate_clip(clip_id: str, req: schemas.DuplicateRequest) -> ProjectView:
        """Duplicate, or paste a copied clip at a place and track."""
        svc.edit(lambda p: ops.duplicate_clip(p, clip_id, req.track_id, req.at))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/crossfade", response_model=ProjectView, tags=["editing"])
    def crossfade_clip(clip_id: str, req: schemas.CrossfadeRequest) -> ProjectView:
        svc.edit(lambda p: ops.crossfade(p, clip_id, req.length))
        return svc.view_required()

    @api.post("/project/tracks/{track_id}/move", response_model=ProjectView, tags=["editing"])
    def move_track(track_id: str, req: schemas.TrackMoveRequest) -> ProjectView:
        svc.edit(lambda p: ops.move_track(p, track_id, req.index))
        return svc.view_required()

    @api.delete("/project/clips/{clip_id}", response_model=ProjectView, tags=["editing"])
    def delete_clip(clip_id: str, linked: bool = False) -> ProjectView:
        svc.edit(lambda p: ops.delete_clip(p, clip_id, linked))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/split", response_model=ProjectView, tags=["editing"])
    def split_clip(clip_id: str, req: schemas.SplitRequest) -> ProjectView:
        svc.edit(lambda p: ops.split_clip(p, clip_id, req.at, req.linked))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/unlink", response_model=ProjectView, tags=["editing"])
    def unlink_clips(clip_id: str) -> ProjectView:
        svc.edit(lambda p: ops.unlink_clips(p, clip_id))
        return svc.view_required()

    @api.post("/project/links", response_model=ProjectView, tags=["editing"])
    def link_clips(req: schemas.LinkRequest) -> ProjectView:
        svc.edit(lambda p: ops.link_clips(p, req.clip_ids))
        return svc.view_required()

    @api.post("/project/clips/{clip_id}/slice", response_model=ProjectView, tags=["editing"])
    def slice_clip(clip_id: str, req: schemas.SliceRequest) -> ProjectView:
        svc.edit(lambda p: ops.slice_clip_to_sample(p, clip_id, req.start, req.end, req.name))
        return svc.view_required()

    @api.patch("/project/samples/{sample_id}", response_model=ProjectView, tags=["editing"])
    def rename_sample(sample_id: str, req: schemas.SamplePatch) -> ProjectView:
        svc.edit(lambda p: ops.rename_sample(p, sample_id, req.name))
        return svc.view_required()

    @api.delete("/project/samples/{sample_id}", response_model=ProjectView, tags=["editing"])
    def delete_sample(sample_id: str) -> ProjectView:
        svc.edit(lambda p: ops.delete_sample(p, sample_id))
        return svc.view_required()

    @api.post("/project/samples/{sample_id}/place", response_model=ProjectView, tags=["editing"])
    def place_sample(sample_id: str, req: schemas.PlaceRequest) -> ProjectView:
        svc.edit(lambda p: ops.place_sample(p, sample_id, req.track_id, req.at))
        return svc.view_required()

    @api.post(
        "/project/placements",
        response_model=schemas.PlacementResult,
        tags=["editing"],
    )
    def place_sources(req: schemas.PlacementRequest) -> schemas.PlacementResult:
        placed = svc.place_sources([(i.source_id, i.track_id, i.name) for i in req.items], req.at)
        out: list[schemas.PlacedClip] = []
        for clip, source in placed:
            blockers = blockers_for_derived(source.derived) if source.derived else []
            out.append(
                schemas.PlacedClip(
                    source_id=source.id,
                    track_id=clip.track_id,
                    clip_id=clip.id,
                    timeline_start=clip.timeline_start,
                    duration=clip.duration,
                    stem=source.derived.stem if source.derived else None,
                    publishable=(not blockers) if source.derived else None,
                    publishing_blockers=blockers,
                )
            )
        return schemas.PlacementResult(placed=out, project=svc.view_required())

    # --- import (streamed upload) -------------------------------------------------------------

    home = Path(os.environ.get("ECOA_HOME") or r"C:\dev\ecoa\ecoa") / "data"

    @api.post("/project/ecoa/notes/search", tags=["audio"])
    def ecoa_notes(query: str = Body(min_length=2, max_length=120)) -> list[str]:
        return ecoa.excerpts(home, query)

    @api.post(
        "/project/sources/{source_id}/transcribe",
        response_model=schemas.JobOut,
        status_code=202,
        tags=["audio"],
    )
    def transcript(source_id: str, language: Literal["en", "pt"] = "en") -> dict[str, Any]:
        def params(root: Path, project: Project) -> dict[str, Any]:
            try:
                media = project.source(source_id).media
            except KeyError:
                raise ProjectNotFoundError("Unknown source") from None
            if not media or media.frames > 600 * project.sample_rate:
                raise ProjectError("Choose an available recording of up to ten minutes")
            return {
                "media": str(layout.resolve_inside(root, media.path)),
                "seconds": media.frames / project.sample_rate,
                "language": language,
                "data_dir": str(settings.data_dir),
            }

        return state.jobs.submit("transcribe_source", svc.read(params)).snapshot()

    @api.get("/project/ecoa", tags=["audio"])
    def ecoa_library() -> list[ecoa.Entry]:
        return [entry for entry, _ in ecoa.library(home)]

    @api.post(
        "/project/ecoa/{item_id}", response_model=schemas.JobOut, status_code=202, tags=["audio"]
    )
    def import_ecoa(
        item_id: str, channels: Literal["keep", "mono", "stereo"] = "keep"
    ) -> dict[str, Any]:
        root = svc.root()
        for entry, path in ecoa.library(home):
            if entry.id == item_id:
                dest = svc.new_incoming_path(path.suffix.lower())
                try:
                    ecoa.stage(path, dest, settings.max_upload_bytes)
                    return submit_import(root, dest, entry.name + path.suffix, channels)
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
        raise HTTPException(404, "Refresh the ECOA library and select an available recording.")

    @api.post("/project/import", response_model=schemas.JobOut, status_code=202, tags=["audio"])
    async def import_audio(
        request: Request,
        filename: str = Query(min_length=1, max_length=255),
        channels: Literal["keep", "mono", "stereo"] = "keep",
    ) -> dict[str, Any]:
        name = Path(filename.replace("\\", "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in layout.SOURCE_EXTENSIONS:
            raise ProjectError(
                f"Unsupported file type '{suffix or name}'. Supported: "
                + ", ".join(sorted(layout.SOURCE_EXTENSIONS))
            )
        root = svc.root()
        dest = svc.new_incoming_path(suffix)
        written = 0
        try:
            with dest.open("wb") as handle:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > settings.max_upload_bytes:
                        raise HTTPException(status_code=413, detail="file too large")
                    handle.write(chunk)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        if written == 0:
            dest.unlink(missing_ok=True)
            raise ProjectError("The file is empty")
        return submit_import(root, dest, name, channels)

    def submit_import(root: Path, dest: Path, name: str, channels: str) -> dict[str, Any]:
        rate = svc.view_required().sample_rate
        job = state.jobs.submit(
            "import_audio",
            {
                "project_dir": str(root),
                "incoming_path": str(dest),
                "original_name": name,
                "sample_rate": rate,
                "channels": channels,
                "origin": "import",
            },
        )
        return job.snapshot()

    @api.post(
        "/project/sources/{source_id}/rebuild",
        response_model=schemas.JobOut,
        status_code=202,
        tags=["audio"],
    )
    def rebuild_source(source_id: str) -> dict[str, Any]:
        root = svc.root()
        source = svc.source_for_rebuild(source_id)
        mono = source.media is not None and source.media.channels == 1
        job = state.jobs.submit(
            "import_audio",
            {
                "project_dir": str(root),
                "original_name": source.original_name,
                "sample_rate": svc.view_required().sample_rate,
                "channels": "mono" if mono else "keep",
                "origin": source.origin,
                "device": source.device,
                "rebuild_source_id": source.id,
                "rebuild_stored_path": source.stored_path,
            },
        )
        return job.snapshot()

    # --- waveform peaks, preview, export --------------------------------------------------------

    @api.get("/project/sources/{source_id}/peaks", response_model=schemas.PeaksOut, tags=["audio"])
    def peaks(
        source_id: str,
        start: int = Query(ge=0),
        end: int = Query(gt=0),
        columns: int = Query(ge=1, le=8192),
    ) -> schemas.PeaksOut:
        def locate(root: Path, p: Project) -> tuple[Path, Path, int]:
            try:
                source = p.source(source_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="source not found") from exc
            if source.media is None:
                raise ProjectError("Waveform data is missing; rebuild this source")
            return root / source.media.peaks_path, root / source.media.path, source.media.frames

        peaks_path, media_path, frames = svc.read(locate)
        if end <= start:
            raise HTTPException(status_code=422, detail="end must be greater than start")
        end = min(end, frames)
        if start >= end:
            raise HTTPException(status_code=422, detail="range is outside the audio")
        try:
            pyramid = peak_cache.get(peaks_path)

            def read_raw(a: int, b: int) -> Any:
                with sf.SoundFile(media_path) as handle:
                    handle.seek(a)
                    return handle.read(b - a, dtype="float32", always_2d=True)

            mins, maxs = read_columns(pyramid, read_raw, start, end, columns)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ProjectError("Waveform data is unreadable; rebuild this source") from exc
        return schemas.PeaksOut(
            start=start,
            end=end,
            columns=columns,
            channels=pyramid.channels,
            scale=SCALE,
            min=[mins[:, c].tolist() for c in range(pyramid.channels)],
            max=[maxs[:, c].tolist() for c in range(pyramid.channels)],
        )

    def wav_response(plan: Any, start: int, end: int, meter: bool = False) -> Any:
        if end <= start:
            raise HTTPException(status_code=422, detail="end must be greater than start")
        limit = int(settings.preview_max_seconds * plan.sample_rate)
        if end - start > limit:
            raise HTTPException(
                status_code=422,
                detail=f"Previews are limited to {settings.preview_max_seconds:.0f} seconds",
            )
        hop = plan.sample_rate // 20
        preview = render_preview(plan, start, end, hop if meter else None)
        response = Response(
            content=preview.wav,
            media_type="audio/wav",
            headers={
                "X-Preview-Clipped-Samples": str(preview.clipped_samples),
                "X-Preview-Peak": f"{preview.peak:.6f}",
            },
        )
        return (response, preview.levels) if meter else response

    # Meter levels of the last few mix previews, by (revision, start, end): the UI asks for them
    # right after the audio, so the preview is not rendered twice.
    levels_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

    @api.get("/project/render", tags=["audio"], response_class=Response)
    def render_mix(start: int = Query(ge=0), end: int = Query(gt=0)) -> Response:
        revision = svc.view_required().revision
        plan = svc.mix_plan()
        response, levels = wav_response(plan, start, end, meter=True)
        if levels is not None:
            levels_cache[(revision, start, end)] = levels
            while len(levels_cache) > 8:
                levels_cache.pop(next(iter(levels_cache)))
        return cast(Response, response)

    @api.get("/project/render/levels", response_model=schemas.LevelsOut, tags=["audio"])
    def render_levels(start: int = Query(ge=0), end: int = Query(gt=0)) -> dict[str, Any]:
        """Peak levels per track and for the master in 50 ms windows over a preview range, for
        meters during playback (the same render as the audio)."""
        revision = svc.view_required().revision
        cached = levels_cache.get((revision, start, end))
        if cached is None:
            _response, cached = wav_response(svc.mix_plan(), start, end, meter=True)
            assert cached is not None
        return {"revision": revision, "start": start, **cached}

    @api.get("/project/samples/{sample_id}/render", tags=["audio"], response_class=Response)
    def render_sample(sample_id: str) -> Response:
        plan = svc.sample_plan(sample_id)
        duration = svc.read(lambda _r, p: ops.sample_by_id(p, sample_id).duration)
        return cast(Response, wav_response(plan, 0, duration))

    @api.get("/project/sources/{source_id}/render", tags=["audio"], response_class=Response)
    def render_source(
        source_id: str, start: int = Query(0, ge=0), end: int | None = Query(None, gt=0)
    ) -> Response:
        """A source on its own, for auditioning it before or without placing it."""
        plan, frames = svc.source_plan(source_id)
        stop = frames if end is None else min(end, frames)
        return cast(Response, wav_response(plan, min(start, max(0, stop - 1)), stop))

    @api.post("/project/exports", response_model=schemas.JobOut, status_code=202, tags=["audio"])
    def create_export(req: schemas.ExportRequest) -> dict[str, Any]:
        """Export a sample or a span of the mix (also used by the assistant)."""
        root = svc.root()

        def build(r: Path, p: Project) -> tuple[Any, int, int, str]:
            if req.kind == "sample":
                if req.sample_id is None:
                    raise ProjectError("sample_id is required to export a sample")
                sample = ops.sample_by_id(p, req.sample_id)
                return ops.sample_plan(p, r, sample.id), 0, sample.duration, sample.name
            if req.start is None or req.end is None or req.end <= req.start:
                raise ProjectError("A non-empty start/end selection is required")
            if req.end > ops.timeline_length(p):
                raise ProjectError("The selection extends past the end of the audio")
            return ops.mix_plan(p, r), req.start, req.end, "selection"

        plan, start, end, default_name = svc.read(build)
        # What the file will contain, recorded with it so a release sheet can say so later.
        contained = svc.read(
            lambda _r, p: [
                s.id for s in ops.export_sources(p, req.kind, req.sample_id, req.start, req.end)
            ]
        )
        job = state.jobs.submit(
            "export_audio",
            {
                "project_dir": str(root),
                "kind": req.kind,
                "plan": plan.to_dict(),
                "start": start,
                "end": end,
                "name": req.name or default_name,
                "format": req.format,
                "subtype": req.subtype,
                "master_lufs": req.master_lufs,
                "describe": {"kind": req.kind, "sample": req.sample_id, "sources": contained},
            },
        )
        return job.snapshot()

    state.actions["export"] = create_export

    @api.get("/project/exports/{filename}", tags=["audio"], response_class=FileResponse)
    def download_export(filename: str) -> FileResponse:
        path = svc.export_path(filename)
        return FileResponse(
            path,
            media_type=_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"),
            filename=path.name,
        )

    @api.post(
        "/project/exports/{filename}/release",
        response_model=release.ReleaseSheet,
        response_model_by_alias=True,
        tags=["audio"],
    )
    def write_release(filename: str, req: release.ReleaseMetadata) -> release.ReleaseSheet:
        """Write a release sheet next to an export. Local only: nothing is uploaded."""
        path = svc.export_path(filename)
        record, snapshot = svc.read(
            lambda _r, p: (
                next(e for e in p.exports if e.filename == filename),
                p.model_copy(deep=True),
            )
        )
        sheet = release.build_sheet(path, snapshot, record, req)
        release.write_sheet(path, sheet)
        return sheet

    @api.get(
        "/project/exports/{filename}/release",
        response_model=release.ReleaseSheet,
        response_model_by_alias=True,
        tags=["audio"],
    )
    def read_release(filename: str) -> release.ReleaseSheet:
        sheet = release.read_sheet(svc.export_path(filename))
        if sheet is None:
            raise ProjectNotFoundError("No release sheet has been saved for this export")
        return sheet

    # --- devices and recording -----------------------------------------------------------

    @api.get("/audio/devices", response_model=schemas.AudioDevices, tags=["recording"])
    def devices() -> dict[str, Any]:
        return state.devices_snapshot()

    @api.post(
        "/audio/devices/refresh", response_model=schemas.JobOut, status_code=202, tags=["recording"]
    )
    def refresh_devices() -> dict[str, Any]:
        return state.start_device_listing().snapshot()

    @api.post("/audio/record", response_model=schemas.JobOut, status_code=202, tags=["recording"])
    def start_recording(req: schemas.RecordRequest) -> dict[str, Any]:
        root = svc.root()
        if state.jobs.active({"record_audio"}):
            raise ProjectError("A recording is already in progress")
        job = state.jobs.submit(
            "record_audio",
            {
                "project_dir": str(root),
                "device_index": req.device_index,
                "device_name": req.device_name,
                "kind": req.kind,
                "max_seconds": min(req.max_seconds, settings.max_recording_seconds),
            },
        )
        return job.snapshot()

    return api
