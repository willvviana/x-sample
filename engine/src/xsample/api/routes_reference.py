"""Reference comparison routes (ADR-0031). All require the API token.

A reference is a recording the owner names by its local path. It is only read: measured by a
worker, played back for A/B at the mix's loudness, never copied into the project, never mixed
into the song and never sent anywhere. Comparisons are sidecars in `analysis/references`; the
manifest is not touched (applying a suggestion goes through the ordinary, undoable edits).
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from xsample.api import schemas
from xsample.audio.ffmpeg import find_tool
from xsample.project import layout, ops
from xsample.project.model import Project
from xsample.project.store import ProjectError

if TYPE_CHECKING:
    from xsample.api.app import EngineState

MAX_BYTES = 1 << 30
PLAY_RATE = 48000
_ID = r"^ref_[0-9a-f]{12}$"


class ReferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=1000)
    name: str | None = Field(default=None, max_length=200)


class ReferenceSummary(BaseModel):
    id: str
    name: str
    path: str
    measured_at: str
    integrated_lufs: float | None
    suggestions: int


def _vocal_kind(p: Project, source_id: str) -> str | None:
    generation = p.source(source_id).generation or {}
    kind = generation.get("vocal_kind")
    return str(kind) if kind else None


def _plans(root: Path, p: Project) -> dict[str, Any]:
    """The mix as it plays now, and (when the project has a lead vocal) the audible lead
    tracks and the audible band rendered apart, at their mix settings."""
    soloing = any(t.solo for t in p.tracks)
    audible = [t for t in p.tracks if not t.muted and (t.solo or not soloing)]
    kinds: dict[str, set[str | None]] = {t.id: set() for t in p.tracks}
    for c in p.clips:
        kinds[c.track_id].add(_vocal_kind(p, c.source_id))
    lead = [t for t in audible if "lead" in kinds[t.id]]
    band = [t for t in audible if kinds[t.id] and kinds[t.id] <= {None}]

    def only(keep: list[Any]) -> dict[str, Any]:
        ids = {t.id for t in keep}
        tracks = [t.model_copy(update={"muted": t.id not in ids, "solo": False}) for t in p.tracks]
        return ops.mix_plan(p.model_copy(update={"tracks": tracks}), root).to_dict()

    end = ops.timeline_length(p)
    if end <= 0:
        raise ProjectError("The timeline is empty; there is no mix to compare")
    return {
        "mix_plan": ops.mix_plan(p, root).to_dict(),
        "lead_plan": only(lead) if lead and band else None,
        "band_plan": only(band) if lead and band else None,
        "end": end,
        "lead_tracks": [{"id": t.id, "name": t.name, "gain": t.gain} for t in lead],
    }


def build_reference_router(state: EngineState) -> APIRouter:
    api = APIRouter()
    svc = state.project

    def folder() -> Path:
        return layout.resolve_inside(svc.root(), layout.REFERENCES)

    def load(reference_id: str) -> dict[str, Any]:
        path = folder() / f"{reference_id}.json"
        if not path.is_file():
            raise HTTPException(404, "No such reference comparison")
        doc: dict[str, Any] = json.loads(path.read_text("utf-8"))
        return doc

    @api.post(
        "/project/references", response_model=schemas.JobOut, status_code=202, tags=["reference"]
    )
    def add_reference(req: ReferenceRequest) -> dict[str, Any]:
        """Measure a reference recording against the current mix (a worker job)."""
        source = Path(req.path.strip().strip('"'))
        if not source.is_absolute() or not source.is_file():
            raise ProjectError("Give the full path of an audio file on this computer")
        if source.suffix.lower() not in layout.SOURCE_EXTENSIONS:
            raise ProjectError(f"{source.suffix or 'This file type'} is not a supported audio file")
        if source.stat().st_size > MAX_BYTES:
            raise ProjectError("The reference is larger than 1 GiB")
        params = svc.read(_plans)
        job = state.jobs.submit(
            "compare_reference",
            {
                "project_dir": str(svc.root()),
                "reference_id": f"ref_{uuid.uuid4().hex[:12]}",
                "reference_path": str(source),
                "name": (req.name or source.stem)[:200],
                **params,
            },
        )
        return job.snapshot()

    @api.get("/project/references", response_model=list[ReferenceSummary], tags=["reference"])
    def list_references() -> list[ReferenceSummary]:
        out = []
        base = folder()
        for path in sorted(base.glob("ref_*.json")) if base.is_dir() else []:
            try:
                doc = json.loads(path.read_text("utf-8"))
            except (OSError, ValueError):
                continue
            out.append(
                ReferenceSummary(
                    id=doc["id"],
                    name=doc["name"],
                    path=doc["path"],
                    measured_at=doc["measured_at"],
                    integrated_lufs=doc["reference"]["loudness"]["integrated_lufs"],
                    suggestions=len(doc["comparison"]["suggestions"]),
                )
            )
        return sorted(out, key=lambda s: s.measured_at, reverse=True)

    @api.get("/project/references/{reference_id}", tags=["reference"])
    def get_reference(reference_id: str = PathParam(pattern=_ID)) -> dict[str, Any]:
        """The measurements, the comparison with the mix and the suggestions."""
        return load(reference_id)

    @api.delete("/project/references/{reference_id}", status_code=204, tags=["reference"])
    def delete_reference(reference_id: str = PathParam(pattern=_ID)) -> Response:
        """Forget a comparison. The reference file itself is never touched."""
        (folder() / f"{reference_id}.json").unlink(missing_ok=True)
        return Response(status_code=204)

    @api.get(
        "/project/references/{reference_id}/audio",
        tags=["reference"],
        response_class=Response,
        responses={200: {"content": {"audio/wav": {}}}},
    )
    def reference_audio(
        reference_id: str = PathParam(pattern=_ID),
        start_s: float = Query(0.0, ge=0.0, le=36000.0),
        seconds: float = Query(30.0, gt=0.0, le=120.0),
    ) -> Response:
        """A stretch of the reference at the mix's integrated loudness, for A/B listening."""
        doc = load(reference_id)
        source = Path(doc["path"])
        if not source.is_file():
            raise ProjectError("The reference file is no longer where it was measured")
        gain = doc["comparison"].get("playback_gain_db") or 0.0
        proc = subprocess.run(
            [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error",
             "-ss", f"{start_s:.3f}", "-t", f"{seconds:.3f}", "-i", str(source), "-map", "0:a:0",
             "-af", f"volume={gain:.2f}dB,alimiter=limit=0.99:level=0", "-ar", str(PLAY_RATE),
             "-ac", "2", "-c:a", "pcm_s16le", "-f", "wav", "-"],
            capture_output=True, check=False, timeout=60,
        )  # fmt: skip
        if proc.returncode != 0 or not proc.stdout:
            raise ProjectError("The reference could not be decoded")
        return Response(proc.stdout, media_type="audio/wav")

    return api
