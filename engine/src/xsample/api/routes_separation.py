"""Source separation routes (S3, ADR-0020). All require the API token.

The engine decides everything that matters: which models exist, what their license evidence
allows for a purpose, whether the source and the disk are fit, and what a stem's integrity is.
The UI only displays it. No route returns an absolute path, a staged path or a worker path.

Starting a separation reuses the existing job lifecycle (progress, cancel via `/jobs/{id}/cancel`,
crash and timeout handling). Promotion into the project is the S2 operation, called by the
engine when the job ends; these routes only report its outcome.
"""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from xsample.audio.errors import AudioError
from xsample.jobs.manager import JobNotFoundError, JobRejectedError
from xsample.project import integrity, ops
from xsample.project.model import Project, Source
from xsample.project.store import (
    ConflictError,
    InsufficientStorageError,
    LicenseRefusedError,
    ProjectError,
    ProjectNotFoundError,
)
from xsample.project.view import ProjectView, source_status
from xsample.separation.builtin import TEST_DOUBLE_NOTE, default_registry
from xsample.separation.disk import require_free
from xsample.separation.engine import SeparatorInfo
from xsample.separation.job import estimate_stem_bytes
from xsample.separation.provenance import blockers_for_derived
from xsample.separation.registry import SeparatorRegistry, UnknownModel, purpose_blockers
from xsample.separation.rights import LicenseEvidence

if TYPE_CHECKING:
    from xsample.api.app import EngineState

SOURCE_ID = r"^src_[0-9a-f]{12}$"
JOB_ID = r"^[0-9a-f]{12}$"
# Purposes a request may name. "research_eval" exists in the rights model but is not offered
# through the API: it needs a recorded owner approval that no endpoint can give.
Purpose = Literal["local_edit", "publishing"]
Backend = Literal["cpu", "directml"]
Rights = Literal["confirmed", "unresolved", "restricted"]
Clearance = Literal["cleared", "unresolved", "restricted"]
IntegrityStatus = Literal["ok", "needs_rebuild", "missing", "damaged"]
# One value that says where the whole workflow stands. A client must treat only `promoted`
# as "the stems are in the project"; `promotion_pending` is not finished.
Phase = Literal[
    "processing",
    "failed",
    "cancelled",
    "promotion_pending",
    "promoted",
    "discarded",
    "promotion_failed",
]
PromotionStatus = Literal["not_applicable", "pending", "done", "discarded", "failed"]
JobStateName = Literal["queued", "running", "cancelling", "succeeded", "failed", "cancelled"]


# --- response models ------------------------------------------------------------------------


class PurposeVerdict(BaseModel):
    allowed: bool
    reasons: list[str]


class LicenseOut(BaseModel):
    """What is known about the rights. Not legal advice; `reasons` say what is missing."""

    clearance: Clearance
    code_license: str
    weights_license: Rights
    commercial_use: Rights
    redistribution: Rights
    training_data: Rights
    outputs: Rights
    checked_on: str
    sources: list[str]
    notes: str
    purposes: dict[str, PurposeVerdict]


class BackendOut(BaseModel):
    id: Backend
    supported_by_model: bool
    # True only where this model's run is verified. A backend merely being present on the
    # machine never counts (CLAUDE.md: availability never implies a model runs on it).
    verified_for_model: bool
    detail: str


class SeparationModelOut(BaseModel):
    id: str
    version: str
    stems: list[str]
    sample_rate: int
    channels: int
    backends: list[BackendOut]
    test_double: bool
    # False for every test double: its stems are not vocals, drums, bass or any instrument.
    genuine_separation: bool
    note: str | None
    license: LicenseOut


class SeparationModelList(BaseModel):
    test_models_enabled: bool
    models: list[SeparationModelOut]


class SeparateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    purpose: Purpose
    backend: Backend = "cpu"
    overlap: float | None = Field(None, ge=0.0, le=0.75)


class PromotionOut(BaseModel):
    status: PromotionStatus
    added: list[str] = []  # source ids of new stems
    existing: list[str] = []  # stems that were already in the project
    repaired: list[str] = []  # stems whose damaged file was restored
    adopted: list[str] = []  # files left by an interrupted promotion and reused
    error: str | None = None


class SeparationJobOut(BaseModel):
    id: str
    state: JobStateName
    progress: float
    message: str | None
    error: str | None
    source_id: str
    model_id: str
    purpose: Purpose
    backend: Backend
    stems: list[str]  # stem names the run produced (empty until it succeeds)
    phase: Phase
    promotion: PromotionOut
    # True once the job is over AND its stems are in the project (or the outcome is known).
    complete: bool
    created_at: float
    started_at: float | None
    finished_at: float | None


class StemUsageOut(BaseModel):
    clips: list[str]
    samples: list[str]
    derived: list[str]
    corrections: bool


class StemIntegrityOut(BaseModel):
    status: IntegrityStatus
    detail: str | None
    # True when the content hash was recomputed for this response (`verify=true`).
    content_verified: bool


class StemProvenanceOut(BaseModel):
    model_id: str
    model_version: str
    model_identity: str
    backend: str
    segment_samples: int
    overlap: float
    resum_error_db: float | None
    parent_pcm_sha256: str
    created_at: str


class StemOut(BaseModel):
    id: str
    name: str
    stem: str
    parent_source_id: str
    parent_name: str | None  # None when the parent is gone (cannot normally happen)
    sha256: str
    pcm_sha256: str
    size_bytes: int
    frames: int | None
    sample_rate: int
    channels: int
    provenance: StemProvenanceOut
    test_double: bool
    genuine_separation: bool
    note: str | None
    license: LicenseOut
    publishable: bool
    publishing_blockers: list[str]
    integrity: StemIntegrityOut
    usage: StemUsageOut
    removable: bool


class StemList(BaseModel):
    stems: list[StemOut]


UNCHECKED_RIGHTS = (
    "X-Sample does not check your rights to imported or recorded audio; "
    "that remains your responsibility."
)


class VerdictSource(BaseModel):
    source_id: str
    name: str
    kind: Literal["stem", "audio"]
    origin: str
    model_id: str | None
    model_version: str | None
    test_double: bool
    clearance: Clearance | None
    # None for audio that is not a stem: nothing is known about its rights here.
    publishable: bool | None
    blockers: list[str]


class LocalVerdict(BaseModel):
    allowed: Literal[True] = True  # saving to this computer is never restricted
    note: str = "The file is written on this computer only."


class PublishingVerdict(BaseModel):
    """Model-license facts only. `blocked=False` is not a clearance of the whole export."""

    blocked: bool
    reasons: list[str]
    unchecked: list[str]


class ExportVerdict(BaseModel):
    kind: Literal["sample", "selection"]
    empty: bool  # nothing audible would be exported
    local: LocalVerdict
    publishing: PublishingVerdict
    sources: list[VerdictSource]


# --- builders ------------------------------------------------------------------------------


def _license_out(evidence: LicenseEvidence, test_double: bool) -> LicenseOut:
    purposes: dict[str, PurposeVerdict] = {}
    for purpose in ("local_edit", "publishing"):
        reasons = evidence.blockers(purpose)
        if test_double and purpose == "publishing":
            reasons = ["this is a test double, not a separation model", *reasons]
        purposes[purpose] = PurposeVerdict(allowed=not reasons, reasons=reasons)
    return LicenseOut(
        clearance=evidence.clearance.value,
        code_license=evidence.code_license,
        weights_license=evidence.weights_license.value,
        commercial_use=evidence.commercial_use.value,
        redistribution=evidence.redistribution.value,
        training_data=evidence.training_data.value,
        outputs=evidence.outputs.value,
        checked_on=evidence.checked_on,
        sources=list(evidence.sources),
        notes=evidence.notes,
        purposes=purposes,
    )


def _backends(info: SeparatorInfo) -> list[BackendOut]:
    out: list[BackendOut] = []
    for backend_id in ("cpu", "directml"):
        declared = backend_id in info.backends
        verified = declared and backend_id == "cpu"
        if not declared:
            detail = "This model does not declare this backend."
        elif verified:
            detail = "CPU is the reference backend."
        else:
            detail = "Declared, but no verified run of this model exists on this backend yet."
        out.append(
            BackendOut(
                id=backend_id,
                supported_by_model=declared,
                verified_for_model=verified,
                detail=detail,
            )
        )
    return out


def _model_out(info: SeparatorInfo) -> SeparationModelOut:
    return SeparationModelOut(
        id=info.id,
        version=info.version,
        stems=list(info.stems),
        sample_rate=info.sample_rate,
        channels=info.channels,
        backends=_backends(info),
        test_double=info.test_double,
        genuine_separation=not info.test_double,
        note=TEST_DOUBLE_NOTE if info.test_double else None,
        license=_license_out(info.license, info.test_double),
    )


def _stem_out(
    root: Path, p: Project, s: Source, problem: str | None, verified: bool
) -> StemOut | None:
    d = s.derived
    if d is None:
        return None
    if problem is not None:
        status: IntegrityStatus = "missing" if problem.startswith("missing") else "damaged"
    else:
        raw = source_status(root, s)
        status = "missing" if raw == "missing_original" else raw
    parent = next((o for o in p.sources if o.id == d.parent_source_id), None)
    usage = ops.stem_usage(p, s.id)
    in_use = any(usage.values())
    evidence = LicenseEvidence.from_json(d.license)
    blockers = blockers_for_derived(d)
    return StemOut(
        id=s.id,
        name=s.original_name,
        stem=d.stem,
        parent_source_id=d.parent_source_id,
        parent_name=parent.original_name if parent is not None else None,
        sha256=s.sha256,
        pcm_sha256=d.pcm_sha256,
        size_bytes=s.size_bytes,
        frames=s.media.frames if s.media is not None else None,
        sample_rate=s.sample_rate,
        channels=s.channels,
        provenance=StemProvenanceOut(
            model_id=d.model_id,
            model_version=d.model_version,
            model_identity=d.model_identity,
            backend=d.backend,
            segment_samples=d.segment_samples,
            overlap=d.overlap,
            resum_error_db=d.resum_error_db,
            parent_pcm_sha256=d.parent_pcm_sha256,
            created_at=d.created_at,
        ),
        test_double=d.test_double,
        genuine_separation=not d.test_double,
        note=TEST_DOUBLE_NOTE if d.test_double else None,
        license=_license_out(evidence, d.test_double),
        publishable=not blockers,
        publishing_blockers=blockers,
        integrity=StemIntegrityOut(
            status=status,
            detail=problem if problem is not None else None,
            content_verified=verified,
        ),
        usage=StemUsageOut(
            clips=usage["clips"],
            samples=usage["samples"],
            derived=usage["derived"],
            corrections=bool(usage["corrections"]),
        ),
        removable=not in_use,
    )


# --- router ---------------------------------------------------------------------------------


def build_separation_router(
    state: EngineState, registry: SeparatorRegistry | None = None
) -> APIRouter:
    api = APIRouter()
    svc = state.project
    settings = state.settings
    reg = registry or default_registry()
    start_lock = threading.Lock()  # one check-then-submit at a time, so requests cannot race

    def visible(info: SeparatorInfo) -> bool:
        return settings.enable_test_separators or not info.test_double

    def lookup(model_id: str) -> SeparatorInfo:
        try:
            info = reg.info(model_id)
        except UnknownModel:
            info = None
        # A hidden test double answers exactly like an unknown id, so listings and errors
        # do not reveal it.
        if info is None or not visible(info):
            raise ProjectNotFoundError(f"Unknown or unavailable separation model '{model_id}'")
        return info

    @api.get("/separation/models", response_model=SeparationModelList, tags=["separation"])
    def models() -> SeparationModelList:
        infos = reg.listing(include_test_doubles=settings.enable_test_separators)
        return SeparationModelList(
            test_models_enabled=settings.enable_test_separators,
            models=[_model_out(i) for i in infos],
        )

    @api.post(
        "/project/sources/{source_id}/separate",
        response_model=SeparationJobOut,
        status_code=202,
        tags=["separation"],
    )
    def start(
        source_id: Annotated[str, PathParam(pattern=SOURCE_ID)], req: SeparateRequest
    ) -> dict[str, Any]:
        info = lookup(req.model_id)
        if req.backend not in info.backends:
            raise ProjectError(
                f"{info.id} does not support the {req.backend} backend "
                f"(supported: {', '.join(info.backends)})"
            )
        reasons = purpose_blockers(info, req.purpose)
        if reasons:
            raise LicenseRefusedError(
                f"{info.id} cannot be used for {req.purpose}: " + "; ".join(reasons)
            )

        def inspect(root: Path, p: Project) -> tuple[Path, dict[str, Any]]:
            try:
                s = p.source(source_id)
            except KeyError as exc:
                raise ProjectNotFoundError("Source not found") from exc
            if s.derived is not None or s.origin == "separation":
                raise ProjectError(
                    "Separating a stem is not supported yet; choose an original audio source"
                )
            status = source_status(root, s)
            if status in {"missing_original", "damaged"}:
                raise ConflictError(
                    f"The audio '{s.original_name}' is {status.replace('_', ' ')}; "
                    "restore or re-import it first"
                )
            if s.media is None or status == "needs_rebuild":
                raise ConflictError(
                    f"The working copy of '{s.original_name}' must be rebuilt before separating"
                )
            return root, {
                "media_path": s.media.path,
                "media_sha256": s.media.pcm_sha256,
                "sample_rate": s.media.sample_rate,
                "frames": s.media.frames,
            }

        root, media = svc.read(inspect)
        if media["sample_rate"] != info.sample_rate:
            raise ProjectError(
                f"The audio is {media['sample_rate']} Hz and {info.id} needs "
                f"{info.sample_rate} Hz; resampling is not part of separation yet"
            )
        try:
            require_free(root, estimate_stem_bytes(info, media["frames"]), "the separated stems")
        except AudioError as exc:
            raise InsufficientStorageError(str(exc)) from exc

        wanted = {
            "source_id": source_id,
            "model_id": info.id,
            "purpose": req.purpose,
            "backend": req.backend,
            "overlap": req.overlap,
        }
        with start_lock:
            for running in state.jobs.active({"separate_audio"}):
                if running["params"]["project_dir"] != str(root):
                    continue
                if all(running["params"].get(k) == v for k, v in wanted.items()):
                    return state.separation_status(running)  # the identical request is running
                raise ConflictError(
                    "Another separation is already running in this project; "
                    "wait for it or cancel it first"
                )
            try:
                job = state.jobs.submit(
                    "separate_audio",
                    {
                        "project_dir": str(root),
                        "run_id": uuid.uuid4().hex,
                        **wanted,
                        **media,
                        # Only the explicit development switch lets a test double run.
                        "allow_test_double": bool(
                            info.test_double and settings.enable_test_separators
                        ),
                    },
                )
            except JobRejectedError as exc:
                raise ProjectError(str(exc)) from exc
            return state.separation_status(job.snapshot())

    @api.get("/separation/jobs/{job_id}", response_model=SeparationJobOut, tags=["separation"])
    def job_status(job_id: Annotated[str, PathParam(pattern=JOB_ID)]) -> dict[str, Any]:
        try:
            snap = state.jobs.get(job_id)
        except JobNotFoundError as exc:
            raise ProjectNotFoundError("Separation job not found") from exc
        if snap["kind"] != "separate_audio":
            raise ProjectNotFoundError("Separation job not found")
        # A job belongs to the project it was started in. While another project is open its
        # id answers like an unknown one. With no project open the view is still available,
        # so a client can learn that its stems were discarded after a close.
        if svc.is_open and snap["params"]["project_dir"] != str(svc.root()):
            raise ProjectNotFoundError("Separation job not found")
        return state.separation_status(snap)

    @api.get("/project/stems", response_model=StemList, tags=["separation"])
    def stems(
        source_id: Annotated[str | None, Query(pattern=SOURCE_ID)] = None,
        verify: bool = False,
    ) -> StemList:
        def collect(root: Path, p: Project) -> tuple[Path, Project, list[Source]]:
            found = [
                s
                for s in p.sources
                if s.derived is not None
                and (source_id is None or s.derived.parent_source_id == source_id)
            ]
            # A copy, so hashing below happens outside the project lock.
            return root, p.model_copy(deep=True), found

        root, snapshot, found = svc.read(collect)
        out: list[StemOut] = []
        for s in found:
            # `verify` re-hashes the file (never from the memo); otherwise size/existence only.
            problem = integrity.stem_problem(root, s, full=verify, cached=False)
            item = _stem_out(root, snapshot, s, problem, verify)
            if item is not None:
                out.append(item)
        return StemList(stems=out)

    @api.get("/project/export-verdict", response_model=ExportVerdict, tags=["separation"])
    def export_verdict(
        kind: Literal["sample", "selection"],
        sample_id: Annotated[str | None, Query(max_length=64)] = None,
        start: Annotated[int | None, Query(ge=0)] = None,
        end: Annotated[int | None, Query(ge=0)] = None,
    ) -> ExportVerdict:
        """What an export would contain and whether model licenses block publishing it.

        Read-only. It never refuses an export: local export stays available for any content."""
        used = svc.read(
            lambda _r, p: [
                s.model_copy(deep=True) for s in ops.export_sources(p, kind, sample_id, start, end)
            ]
        )
        sources: list[VerdictSource] = []
        reasons: list[str] = []
        unchecked: list[str] = []
        for s in used:
            d = s.derived
            if d is None:
                sources.append(
                    VerdictSource(
                        source_id=s.id,
                        name=s.original_name,
                        kind="audio",
                        origin=s.origin,
                        model_id=None,
                        model_version=None,
                        test_double=False,
                        clearance=None,
                        publishable=None,
                        blockers=[],
                    )
                )
                continue
            blockers = blockers_for_derived(d)
            sources.append(
                VerdictSource(
                    source_id=s.id,
                    name=s.original_name,
                    kind="stem",
                    origin=s.origin,
                    model_id=d.model_id,
                    model_version=d.model_version,
                    test_double=d.test_double,
                    clearance=LicenseEvidence.from_json(d.license).clearance.value,
                    publishable=not blockers,
                    blockers=blockers,
                )
            )
            reasons.extend(f"{s.original_name}: {b}" for b in blockers)
        if sources:
            # A stem is made from audio the user brought in, so the note applies to it too.
            unchecked.append(UNCHECKED_RIGHTS)
        return ExportVerdict(
            kind=kind,
            empty=not sources,
            local=LocalVerdict(),
            publishing=PublishingVerdict(
                blocked=bool(reasons), reasons=reasons, unchecked=unchecked
            ),
            sources=sources,
        )

    @api.delete("/project/stems/{stem_id}", response_model=ProjectView, tags=["separation"])
    def remove_stem(stem_id: Annotated[str, PathParam(pattern=SOURCE_ID)]) -> ProjectView:
        # Refusal (409) comes from the edit itself, under the project lock, so a clip added a
        # moment earlier cannot be orphaned. Files stay on disk (garbage collection is later).
        svc.remove_stem(stem_id)
        return svc.view_required()

    return api
