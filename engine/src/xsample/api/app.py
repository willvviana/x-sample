"""FastAPI application factory."""

from __future__ import annotations

import contextlib
import logging
import platform
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from xsample import __version__, timing
from xsample.api import schemas
from xsample.api.routes_analysis import build_analysis_router
from xsample.api.routes_assistant import build_assistant_router
from xsample.api.routes_generation import build_generation_router
from xsample.api.routes_project import build_router
from xsample.api.routes_reference import build_reference_router
from xsample.api.routes_separation import build_separation_router
from xsample.api.security import make_guard, make_token_dependency
from xsample.audio.errors import AudioError
from xsample.config import EngineSettings
from xsample.jobs.manager import Job, JobManager, JobNotFoundError, JobRejectedError, JobState
from xsample.project.service import ProjectService
from xsample.project.store import ProjectError
from xsample.runtime import win_gpu
from xsample.runtime.probe_cache import ProbeCache
from xsample.runtime.registry import ModelRegistry

log = logging.getLogger("xsample.api")


class EngineState:
    """Shared engine state: job manager, detection results and probe cache."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.probe_cache = ProbeCache(settings.probe_cache_path)
        self._lock = threading.Lock()
        self.detection: dict[str, Any] = {"state": "pending"}
        self.devices: dict[str, Any] = {"state": "pending"}
        self.project = ProjectService(settings)
        # What happened to each finished separation's stems (job id -> outcome). In memory:
        # the project itself is the durable record.
        self._promotions: dict[str, dict[str, Any]] = {}
        self.jobs = JobManager(settings, on_finished=self._on_job_finished)
        # Engine operations other routers may start on the user's behalf (the assistant runs
        # a confirmed plan through the same functions as the Editor's buttons).
        self.actions: dict[str, Callable[..., Any]] = {}

    def start_device_listing(self) -> Job:
        """Enumerates audio devices in a worker; no stream is opened, so no mic access happens."""
        job = self.jobs.submit("list_audio_devices")
        with self._lock:
            self.devices = {**self.devices, "state": "running", "job_id": job.id}
        return job

    def devices_snapshot(self) -> dict[str, Any]:
        with self._lock:
            d = dict(self.devices)
        result = d.get("result") or {}
        return {
            "state": d.get("state", "pending"),
            "updated_at": d.get("updated_at"),
            "error": d.get("error"),
            "microphones": result.get("microphones", []),
            "loopbacks": result.get("loopbacks", []),
        }

    def _apply_project_job(self, job: Job) -> None:
        """Fold a finished audio job back into the open project (manifest is engine-owned)."""
        if job.state is not JobState.SUCCEEDED or not job.result:
            return
        try:
            if job.kind == "import_audio":
                self.project.apply_import(job.result, job.params)
                chain = job.params.get("chain") or []
                if chain:  # the next part of a composition, in order
                    self.jobs.submit("import_audio", {**chain[0], "chain": chain[1:]})
            elif job.kind == "export_audio":
                self.project.apply_export(job.result, job.params)
            elif job.kind == "record_audio":
                # Recordings become ordinary sources through the same import path.
                self.jobs.submit(
                    "import_audio",
                    {
                        "project_dir": job.params["project_dir"],
                        "incoming_path": job.result["path"],
                        "original_name": Path(job.result["path"]).name,
                        "sample_rate": self.project.view_required().sample_rate,
                        "channels": "keep",
                        "origin": "recording",
                        "device": job.result.get("device"),
                    },
                )
        except ProjectError:
            log.exception("could not apply finished %s job", job.kind)

    def start_detection(self) -> Job:
        job = self.jobs.submit("detect_backends")
        with self._lock:
            self.detection = {
                "state": "running",
                "job_id": job.id,
                "result": self.detection.get("result"),
            }
        return job

    def _on_job_finished(self, job: Job) -> None:
        if job.kind == "detect_backends":
            with self._lock:
                if job.state is JobState.SUCCEEDED:
                    self.detection = {
                        "state": "ready",
                        "job_id": job.id,
                        "updated_at": job.finished_at,
                        "result": job.result,
                    }
                else:
                    self.detection = {
                        "state": "failed",
                        "job_id": job.id,
                        "updated_at": job.finished_at,
                        "error": job.error or str(job.state),
                    }
        elif job.kind == "list_audio_devices":
            with self._lock:
                ok = job.state is JobState.SUCCEEDED
                self.devices = {
                    "state": "ready" if ok else "failed",
                    "updated_at": job.finished_at,
                    "result": job.result if ok else self.devices.get("result"),
                    "error": None if ok else (job.error or str(job.state)),
                }
        elif job.kind == "separate_audio":
            if job.state is JobState.SUCCEEDED and job.result:
                self._promote_separation(job)
            else:
                self._clean_failed_separation(job)
        elif job.kind in {"generate_audio", "compose_music"}:
            if job.state is not JobState.SUCCEEDED:
                # A killed worker (timeout, crash, forced cancel) cannot clean up itself.
                from xsample.generation import job as generation_job

                with contextlib.suppress(OSError, ValueError, KeyError):
                    generation_job.cleanup(Path(job.params["project_dir"]), job.params["run_id"])
        elif job.kind in {"import_audio", "export_audio", "record_audio"}:
            self._apply_project_job(job)
        elif (
            job.kind == "probe"
            and job.state is JobState.SUCCEEDED
            and job.result
            and not job.result.get("cached")
        ):
            self.probe_cache.put(job.result["record"])

    def _promote_separation(self, job: Job) -> None:
        """Make a finished separation durable, or discard it if the project is gone."""
        assert job.result is not None
        outcome: dict[str, Any] = {
            "status": "failed",
            "error": "The stems could not be added to the project; see the engine log",
        }
        try:
            report = self.project.apply_separation(job.result, job.params)
            outcome = {
                "status": "discarded" if report.discarded else "done",
                "added": list(report.added),
                "existing": list(report.existing),
                "repaired": list(report.repaired),
                "adopted": list(report.adopted),
                "error": (
                    "The project was closed or changed before the stems were added; "
                    "they were discarded"
                    if report.discarded
                    else None
                ),
            }
        except ProjectError as exc:
            log.exception("could not add separated stems to the project")
            outcome["error"] = str(exc)  # user-facing text, no paths
        except (AudioError, OSError):
            log.exception("could not add separated stems to the project")
        finally:
            with self._lock:
                self._promotions[job.id] = outcome

    def separation_status(self, snap: dict[str, Any]) -> dict[str, Any]:
        """The public view of a `separate_audio` job: no paths, with the promotion outcome."""
        params = snap["params"]
        succeeded = snap["state"] == "succeeded"
        with self._lock:
            outcome = self._promotions.get(snap["id"])
        if not succeeded:
            promotion: dict[str, Any] = {"status": "not_applicable"}
        elif outcome is None:
            promotion = {"status": "pending"}  # job over, stems not yet in the project
        else:
            promotion = outcome
        terminal = snap["state"] in {"succeeded", "failed", "cancelled"}
        phase = {
            "queued": "processing",
            "running": "processing",
            "cancelling": "processing",
            "failed": "failed",
            "cancelled": "cancelled",
        }.get(snap["state"])
        if phase is None:  # the job succeeded: what became of its stems?
            phase = {
                "pending": "promotion_pending",
                "done": "promoted",
                "discarded": "discarded",
                "failed": "promotion_failed",
            }[promotion["status"]]
        result = snap.get("result") or {}
        return {
            "id": snap["id"],
            "state": snap["state"],
            "progress": snap["progress"],
            "message": snap["message"],
            "error": snap["error"],
            "source_id": params["source_id"],
            "model_id": params["model_id"],
            "purpose": params["purpose"],
            "backend": params["backend"],
            "stems": [str(e["stem"]) for e in result.get("stems", [])] if succeeded else [],
            "phase": phase,
            "promotion": promotion,
            "complete": terminal and promotion["status"] != "pending",
            "created_at": snap["created_at"],
            "started_at": snap["started_at"],
            "finished_at": snap["finished_at"],
        }

    def public_job(self, snap: dict[str, Any]) -> dict[str, Any]:
        """Generic job routes must not leak a separation's project or staging paths."""
        if snap["kind"] != "separate_audio":
            return snap
        view = self.separation_status(snap)
        return {
            **snap,
            "params": {
                k: snap["params"][k]
                for k in ("source_id", "model_id", "purpose", "backend", "overlap")
            },
            "result": {
                "stems": view["stems"],
                "phase": view["phase"],
                "promotion": view["promotion"],
            }
            if snap["state"] == "succeeded"
            else None,
        }

    @staticmethod
    def _clean_failed_separation(job: Job) -> None:
        """A worker that was killed (timeout, crash, forced cancel) cannot clean up itself."""
        if job.state is JobState.SUCCEEDED:
            return  # the staged stems are consumed by the project step
        from xsample.separation import job as separation_job

        with contextlib.suppress(OSError, ValueError, KeyError):
            separation_job.cleanup(Path(job.params["project_dir"]), job.params["run_id"])

    def detection_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.detection)


def _system_info(state: EngineState) -> schemas.SystemInfo:
    settings = state.settings
    detection = state.detection_snapshot()
    result = detection.get("result") or {}
    detected = result.get("backends", {})
    passing = {r["backend"] for r in state.probe_cache.all() if r.get("status") == "pass"}

    backends = []
    for backend_id in ("cpu", "directml", "vulkan"):
        info = detected.get(backend_id, {})
        backends.append(
            schemas.BackendStatus(
                id=backend_id,
                state=info.get("state", "unknown"),
                detail=info.get("detail"),
                devices=info.get("devices", []),
                claims_model_support=backend_id in passing,
            )
        )

    memory = psutil.virtual_memory()
    return schemas.SystemInfo(
        engine_version=__version__,
        python_version=platform.python_version(),
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        cpu=schemas.CpuInfo(
            name=win_gpu.cpu_name(),
            cores=psutil.cpu_count(logical=False),
            threads=psutil.cpu_count(logical=True),
        ),
        memory=schemas.MemoryInfo(total_bytes=memory.total, available_bytes=memory.available),
        gpus=[
            schemas.GpuInfo(name=g.name, vram_bytes=g.vram_bytes, driver_version=g.driver_version)
            for g in win_gpu.registry_gpus()
        ],
        backends=backends,
        detection=schemas.DetectionInfo(
            state=detection.get("state", "pending"),
            job_id=detection.get("job_id"),
            updated_at=detection.get("updated_at"),
            error=detection.get("error"),
            runtime_version=result.get("runtime_version"),
        ),
        budgets=schemas.Budgets(
            vram_budget_bytes=settings.vram_budget_bytes,
            worker_memory_limit_bytes=settings.worker_memory_limit_bytes,
            max_concurrent_jobs=settings.max_concurrent_jobs,
        ),
        test_tasks_enabled=settings.enable_test_tasks,
    )


def create_app(settings: EngineSettings) -> FastAPI:
    state = EngineState(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if settings.detect_on_startup:
            state.start_detection()
            state.start_device_listing()
        yield
        state.jobs.shutdown()
        state.project.close()

    app = FastAPI(
        title="X-Sample Engine",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.engine = state

    @app.exception_handler(ProjectError)
    async def project_error(_: Request, exc: ProjectError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    app.middleware("http")(make_guard(settings))

    if settings.timing_log is not None:
        timing.enable(settings.timing_log)

        # Added last, so it is outermost and its time includes the guard.
        @app.middleware("http")
        async def timed(
            request: Request, call_next: Callable[[Request], Awaitable[Response]]
        ) -> Response:
            with timing.request(request.method) as info:
                try:
                    response = await call_next(request)
                finally:
                    # The template, never the path: paths carry file names and ids.
                    info["route"] = getattr(request.scope.get("route"), "path", None)
                info["status"] = response.status_code
                return response

    @app.get("/api/health", response_model=schemas.Health, tags=["system"])
    def health() -> schemas.Health:
        return schemas.Health(status="ok", version=__version__)

    api = APIRouter(prefix="/api", dependencies=[Depends(make_token_dependency(settings))])

    @api.get("/system", response_model=schemas.SystemInfo, tags=["system"])
    def system() -> schemas.SystemInfo:
        return _system_info(state)

    @api.post("/backends/detect", response_model=schemas.JobOut, status_code=202, tags=["system"])
    def detect() -> dict[str, Any]:
        return state.start_detection().snapshot()

    @api.get("/probes", response_model=list[schemas.ProbeRecord], tags=["backends"])
    def probes() -> list[dict[str, Any]]:
        return state.probe_cache.all()

    @api.post("/probes", response_model=schemas.JobOut, status_code=202, tags=["backends"])
    def run_probe(request: schemas.ProbeRequest) -> dict[str, Any]:
        job = state.jobs.submit(
            "probe",
            request.model_dump(),
            extra_params={"cache_path": str(settings.probe_cache_path)},
        )
        return job.snapshot()

    @api.get("/models", response_model=list[schemas.ModelInfo], tags=["models"])
    def models() -> list[schemas.ModelInfo]:
        registry = ModelRegistry.load(settings.models_dir)
        return [
            schemas.ModelInfo(
                id=e.id,
                name=e.name,
                version=e.version,
                license=e.license,
                size_bytes=e.size_bytes,
                candidate_backends=list(e.candidate_backends),
                status=registry.verify(e).value,
            )
            for e in registry.entries()
        ]

    @api.get("/jobs", response_model=list[schemas.JobOut], tags=["jobs"])
    def list_jobs() -> list[dict[str, Any]]:
        return [state.public_job(j) for j in state.jobs.list()]

    @api.post("/jobs", response_model=schemas.JobOut, status_code=202, tags=["jobs"])
    def submit_job(request: schemas.JobRequest) -> dict[str, Any]:
        try:
            return state.public_job(
                state.jobs.submit(request.kind, request.params, public=True).snapshot()
            )
        except JobRejectedError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/jobs/{job_id}", response_model=schemas.JobOut, tags=["jobs"])
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            return state.public_job(state.jobs.get(job_id))
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @api.post("/jobs/{job_id}/cancel", response_model=schemas.JobOut, tags=["jobs"])
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return state.public_job(state.jobs.cancel(job_id))
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @api.post("/jobs/{job_id}/stop", response_model=schemas.JobOut, tags=["jobs"])
    def stop_job(job_id: str) -> dict[str, Any]:
        try:
            return state.public_job(state.jobs.stop(job_id))
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    api.include_router(build_router(state))
    api.include_router(build_analysis_router(state))
    api.include_router(build_separation_router(state))
    api.include_router(build_assistant_router(state))
    api.include_router(build_generation_router(state))
    api.include_router(build_reference_router(state))
    app.include_router(api)

    @app.api_route("/api/{rest:path}", methods=["GET", "POST"], include_in_schema=False)
    def api_not_found(rest: str) -> None:
        raise HTTPException(status_code=404, detail="not found")

    if settings.ui_dist is not None and (settings.ui_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=settings.ui_dist, html=True), name="ui")
    else:
        log.info("UI build not found; serving API only")

    app.state.started_at = time.time()
    return app


def openapi_schema(settings: EngineSettings) -> dict[str, Any]:
    from fastapi.openapi.utils import get_openapi

    app = create_app(settings)
    return get_openapi(title=app.title, version=app.version, routes=app.routes)
