"""Generation routes (ADR-0025): capabilities, takes, lyrics. All require the API token.

A generation is a `generate_audio` job that writes a take under `generated/` in the open
project. The take is previewed from there; accepting it imports it as a source on its own
track (the ordinary import path), after which it is edited like any other audio.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from xsample.analysis.effective import effective
from xsample.analysis.schema import AnalysisResult
from xsample.api import schemas
from xsample.generation import (
    arranger,
    brief,
    compose_job,
    composer,
    instruments,
    prosody,
    runtime,
    song_window,
    songwriting,
)
from xsample.generation import job as generation_job
from xsample.generation import vocals as vocals_mod
from xsample.jobs.manager import JobNotFoundError, JobRejectedError
from xsample.project import layout
from xsample.project.model import AnalysisCorrections, Project, Source
from xsample.project.store import ConflictError, ProjectError, ProjectNotFoundError
from xsample.project.view import ProjectView

if TYPE_CHECKING:
    from xsample.api.app import EngineState

Task = Literal["music", "instrument", "vocals", "transform", "composition"]
TAKE_KINDS = {"generate_audio", "compose_music"}
GENERATION_KINDS = {*TAKE_KINDS, "write_lyrics"}
SEPARATION_BLOCKER = (
    "No separation model with cleared rights is installed. Every open model checked "
    "(HTDemucs, Open-Unmix, Spleeter, MDX, RoFormer) has weights whose license or "
    "training-data rights are unresolved or non-commercial (docs/SEPARATION_LICENSES.md). "
    "HTDemucs remains research-only."
)
_KEYS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GenerationRequest(_Req):
    protect_edges: bool | None = None
    task: Task
    engine: Literal["acestep", "arranger"] | None = None
    prompt: str = Field("", max_length=2000)
    lyrics: str = Field("", max_length=6000)
    vocal_language: str = Field("en", pattern=r"^[a-z]{2,8}$")
    instrument: str | None = Field(None, pattern=r"^[a-z]{3,12}$")
    vocal_kind: Literal["lead", "backing"] = "lead"
    source_id: str | None = Field(None, pattern=r"^src_[0-9a-f]{12}$")
    reference_source_id: str | None = Field(None, pattern=r"^src_[0-9a-f]{12}$")
    duration_s: float = Field(30.0, ge=5.0, le=480.0)
    fidelity: float = Field(0.8, ge=0.1, le=1.0)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    backend: Literal["auto", "vulkan", "cpu"] = "auto"


class BriefRequest(_Req):
    text: str = Field(max_length=2000)


class BriefOut(BaseModel):
    """What the keyword reader took from a description (it is not a language model)."""

    genre: str
    style: Literal["ballad", "pop", "jazz", "ambient"]
    mood: str
    bpm: float
    key: str
    duration_s: float
    instruments: list[str]
    unsupported_instruments: list[str]
    vocals: bool
    recommended_engine: Literal["composer", "acestep"]
    recommended_because: str
    understood: list[str]
    assumed: list[str]
    sections: list[str]
    planned_duration_s: float


class CompositionRequest(_Req):
    """A structured composition. Fields left out are read from the description."""

    description: str = Field("", max_length=2000)
    title: str | None = Field(None, min_length=1, max_length=100)
    style: Literal["ballad", "pop", "jazz", "ambient"] | None = None
    bpm: float | None = Field(None, ge=40.0, le=200.0)
    key: str | None = Field(None, max_length=20)
    duration_s: float | None = Field(None, ge=10.0, le=600.0)
    instruments: list[str] | None = Field(None, min_length=1, max_length=9)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    # "song": introduction, verse, chorus and ending (for sung pieces); "auto": the
    # instrumental forms.
    form: Literal["auto", "song"] = "auto"
    # "composer": the composer's own playing (as before). "phrased": the performance layer
    # (ADR-0032) plays the written score by phrase: dynamics, voicing, rubato, pedalling,
    # legato and vibrato by rule, nothing random.
    performance: Literal["composer", "phrased"] = "composer"
    # "vocal" (song form only): the piano and the violin leave room for a singer in the sung
    # sections from the start (ADR-0034; played by the performance layer). Once a lead is
    # sung, "Arrange around the vocal" follows its actual phrases.
    focus: Literal["instrumental", "vocal"] = "instrumental"
    # Optional sampled instruments (ADR-0033), e.g. {"piano": "salamander"}. A renderer that is
    # not installed is refused here; one that fails its checks in the worker falls back to the
    # SoundFont and the take says so.
    renderers: dict[Literal["piano"], Literal["soundfont", "salamander"]] = Field(
        default_factory=dict
    )


class RevisionRequest(_Req):
    """A change to one instrument of a composition in the project.

    `source_id` is the part to change (regenerate, replace) or any part of the piece (add).
    `sections` are indexes into the piece's sections; empty means the whole part."""

    source_id: str = Field(min_length=1, max_length=64)
    action: Literal["regenerate", "replace", "add"]
    instrument: str | None = Field(None, pattern=r"^[a-z]{2,16}$")
    sections: list[int] = Field(default_factory=list, max_length=64)


class ArrangementRequest(_Req):
    """A new arrangement of a composition in the project (ADR-0034); `source_id` is any part.

    mode "vocal": the piano and the violin are re-voiced around the lead vocal on the timeline
    (or around the sung sections of the plan when there is none yet) and step back in the mix
    while the singer sings; mode "instrumental": the score as written. Both share the stored
    score: changing the mode never loses it.

    A setting left out keeps the value of the arrangement on the timeline (or the default), so
    "let the violin answer" after "make the piano softer" keeps the softer piano."""

    source_id: str = Field(min_length=1, max_length=64)
    mode: Literal["vocal", "instrumental"] = "vocal"
    # 0 = the piano plays as written under the voice .. 1 = it steps back the most.
    piano_under_voice: float | None = Field(None, ge=0.0, le=1.0)
    violin_under_voice: Literal["sustain", "silent", "as_written"] | None = None
    violin_answers: bool | None = None
    # Section names where the instruments' own melody is reduced even without singing.
    reduce_melody_sections: list[str] | None = Field(None, max_length=16)
    # How far the instruments step back in the mix while the singer sings (0 = not at all).
    vocal_front: float | None = Field(None, ge=0.0, le=1.0)
    renderers: dict[Literal["piano"], Literal["soundfont", "salamander"]] | None = None


class VocalRequest(_Req):
    """Sung vocals over a composition in the project (ADR-0029). `source_id` is any part of the
    piece. The lyrics are tagged with the piece's sections or with song parts; sections without
    lines stay instrumental."""

    source_id: str = Field(min_length=1, max_length=64)
    lyrics: str = Field(min_length=1, max_length=6000)
    # "harmony": a third above or below the lead on the timeline, written from it
    # (generation/harmony.py, no model); "backing": ACE-Step's backing vocals (experimental:
    # they tend to double the lead, docs/V030.md Phase 4B).
    vocal_kind: Literal["lead", "backing", "harmony"] = "lead"
    harmony: Literal["above", "below"] = "above"
    # Section names (or song parts such as "Chorus") the harmony is in; empty = every
    # section with lyrics.
    sections: list[str] = Field(default_factory=list, max_length=32)
    voice: Literal["female", "male", "any"] = "any"
    prompt: str = Field("", max_length=300)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    backend: Literal["auto", "vulkan", "cpu"] = "auto"


class CompositionPart(BaseModel):
    source_id: str
    slug: str
    name: str
    run_id: str
    track_ids: list[str]


class CompositionInfo(BaseModel):
    """A composition in the project as it is now: which source plays each part."""

    composition_id: str
    title: str
    key: str | None
    bpm: float | None
    sections: list[dict[str, Any]]
    parts: list[CompositionPart]
    instruments_available: list[str]
    # Empty lyrics with one tag per section that can be sung (ADR-0029).
    lyrics_template: str = ""


class LyricsRequest(_Req):
    prompt: str = Field(min_length=3, max_length=2000)
    vocal_language: str = Field("en", pattern=r"^[a-z]{2,8}$")
    backend: Literal["auto", "vulkan", "cpu"] = "auto"
    # Optional songwriting direction (generation/songwriting.py); "none" keeps the prompt as is.
    direction: Literal["none", "worship"] = "none"
    worship_style: str = Field("worship", pattern=r"^[a-z_]{2,24}$")
    passage: str = Field("", max_length=80)
    theme: str = Field("", max_length=300)
    mood: str = Field("", max_length=120)
    vocal_style: str = Field("", max_length=120)
    instruments: str = Field("", max_length=200)


class SongwritingOptions(BaseModel):
    directions: dict[str, str]
    worship_styles: dict[str, str]
    passages: dict[str, str]


class LyricsText(_Req):
    text: str = Field(max_length=20000)


class AcceptRequest(_Req):
    at: int | None = Field(None, ge=0)
    track_name: str | None = Field(None, min_length=1, max_length=120)


class EngineInfo(BaseModel):
    id: str
    name: str
    kind: str
    available: bool
    reason: str | None
    license: str
    version: str
    device: str


class GenerationCapability(BaseModel):
    id: Literal[
        "composition",
        "music",
        "instrument",
        "vocals",
        "lyrics",
        "transform",
        "reference",
        "separation",
    ]
    label: str
    available: bool
    engines: list[str]
    reason: str | None
    detail: str


class InstrumentOut(BaseModel):
    id: str
    label: str


class GenerationCapabilities(BaseModel):
    engines: list[EngineInfo]
    capabilities: list[GenerationCapability]
    instruments: list[InstrumentOut]
    composer_instruments: list[InstrumentOut]
    default_backend: Literal["vulkan", "cpu"]


class GenerationJob(BaseModel):
    id: str
    kind: Literal["generate_audio", "compose_music", "write_lyrics"]
    state: str
    progress: float
    message: str | None
    error: str | None
    task: str
    engine: str
    title: str
    run_id: str | None
    backend: str
    estimate_s: float | None
    created_at: float
    started_at: float | None
    finished_at: float | None
    take: dict[str, Any] | None = None
    lyrics: dict[str, Any] | None = None


class Generations(BaseModel):
    takes: list[dict[str, Any]]
    jobs: list[GenerationJob]


class Estimate(BaseModel):
    seconds: float
    backend: str
    basis: Literal["measured", "default"]


def _take_meta(folder: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((folder / generation_job.TAKE_META).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not (folder / generation_job.TAKE_AUDIO).is_file():
        return None
    return data


def build_generation_router(state: EngineState) -> APIRouter:
    api = APIRouter()
    svc = state.project
    paths = runtime.Paths(state.settings.data_dir)
    estimates: dict[str, float] = {}

    def default_backend() -> Literal["vulkan", "cpu"]:
        result = state.detection_snapshot().get("result") or {}
        vulkan = (result.get("backends") or {}).get("vulkan") or {}
        return "vulkan" if vulkan.get("state") == "available" else "cpu"

    def backend_for(requested: str) -> Literal["vulkan", "cpu"]:
        if requested == "cpu":
            return "cpu"
        if requested == "vulkan" and default_backend() != "vulkan":
            raise ProjectError("No Vulkan GPU was detected; choose CPU")
        return default_backend()

    def timing_key(task: str, engine: str, backend: str, reference: bool = False) -> str:
        if engine == "arranger":
            return "arranger:cpu"
        if engine == "composer":
            return compose_job.TIMING_KEY
        variant = "base" if task in ("instrument", "vocals") else "turbo"
        return f"{variant}:{backend}"

    def view(snap: dict[str, Any]) -> GenerationJob:
        p = snap["params"]
        result = snap.get("result") or {}
        lyrics = snap["kind"] == "write_lyrics"
        return GenerationJob(
            id=snap["id"],
            kind=snap["kind"],
            state=snap["state"],
            progress=snap["progress"],
            message=snap["message"],
            error=snap["error"],
            task="lyrics" if lyrics else p.get("task", "composition"),
            engine="acestep" if lyrics else p.get("engine", "composer"),
            title="Lyrics" if lyrics else p.get("title", ""),
            run_id=None if lyrics else p["run_id"],
            backend=p.get("backend", "cpu"),
            estimate_s=estimates.get(snap["id"]),
            created_at=snap["created_at"],
            started_at=snap["started_at"],
            finished_at=snap["finished_at"],
            take=result.get("take") if snap["state"] == "succeeded" and not lyrics else None,
            lyrics=result if snap["state"] == "succeeded" and lyrics else None,
        )

    def generation_jobs(root: Path | None) -> list[GenerationJob]:
        out = []
        for snap in state.jobs.list():
            if snap["kind"] not in GENERATION_KINDS:
                continue
            if snap["kind"] in TAKE_KINDS and (
                root is None or Path(snap["params"]["project_dir"]).resolve() != root
            ):
                continue
            out.append(view(snap))
        return out

    def analysis_result(root: Path, source: Source) -> AnalysisResult | None:
        """The newest analysis of a source with the user's corrections applied, if any."""
        folder = root / layout.ANALYSIS_RESULTS / source.id
        try:
            files = sorted(folder.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        except OSError:
            return None
        for file in files:
            try:
                result = AnalysisResult.model_validate_json(file.read_bytes())
            except (OSError, ValidationError):
                continue
            if source.media is not None and result.media_sha256 != source.media.pcm_sha256:
                continue
            return result
        return None

    def analysis_of(root: Path, project: Project, source: Source) -> Any | None:
        result = analysis_result(root, source)
        return (
            effective(result, project.analysis.get(source.id, AnalysisCorrections()))
            if result
            else None
        )

    @api.get("/project/sources/{source_id}/song-window", tags=["generation"])
    def window(source_id: str, seconds: float) -> song_window.Window | None:
        def read(root: Path, project: Project) -> song_window.Window | None:
            try:
                source = project.source(source_id)
            except KeyError:
                raise ProjectNotFoundError("Unknown recording") from None
            result = analysis_result(root, source)
            if not result:
                return None
            return song_window.estimate(result, seconds)

        return svc.read(read)

    # --- capabilities -----------------------------------------------------------------------

    @api.get("/generation/capabilities", response_model=GenerationCapabilities, tags=["generation"])
    def capabilities() -> GenerationCapabilities:
        device = default_backend()
        turbo = runtime.acestep_problem(paths)
        base = runtime.acestep_problem(paths, need_base=True)
        lm = runtime.acestep_problem(paths, need_lm=True)
        arr = runtime.arranger_problem(paths)
        salamander = instruments.problem(instruments.InstrumentPaths(paths.data_dir), "salamander")
        engines = [
            EngineInfo(
                id="acestep",
                name="ACE-Step 1.5",
                kind="generative audio model, run locally by acestep.cpp",
                available=turbo is None,
                reason=turbo,
                license=runtime.ACESTEP_LICENSE,
                version=f"acestep.cpp {runtime.ACESTEP_COMMIT[:7]}, Q8 weights",
                device="GPU (Vulkan)" if device == "vulkan" else "CPU",
            ),
            EngineInfo(
                id="composer",
                name="Structured Composition",
                kind="a complete piece written as notes by X-Sample's rules and rendered one "
                "instrument at a time with a SoundFont; not a neural model",
                available=arr is None,
                reason=arr,
                license=f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
                version=f"FluidSynth {runtime.FLUIDSYNTH_VERSION}, {runtime.SOUNDFONT}",
                device="CPU",
            ),
            EngineInfo(
                id="arranger",
                name="Arranger + FluidSynth",
                kind="notes written from the analysis (beats, chords, key), played by a "
                "SoundFont; not a neural model",
                available=arr is None,
                reason=arr,
                license=f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
                version=f"FluidSynth {runtime.FLUIDSYNTH_VERSION}, {runtime.SOUNDFONT}",
                device="CPU",
            ),
            EngineInfo(
                id="salamander",
                name="Salamander Grand Piano (sampled piano for compositions)",
                kind="an optional sampled piano (16 velocity layers, release and resonance "
                "samples) played by sfizz; not a neural model",
                available=salamander is None,
                reason=salamander,
                license=f"sfizz {instruments.SFIZZ_LICENSE}; {instruments.SALAMANDER_LICENSE}",
                version=f"sfizz {instruments.SFIZZ_VERSION}, Salamander Grand Piano V3 "
                f"(sfzinstruments {instruments.SALAMANDER_COMMIT[:7]})",
                device="CPU",
            ),
        ]

        def cap(
            cid: Any, label: str, problems: dict[str, str | None], detail: str
        ) -> GenerationCapability:
            usable = [e for e, problem in problems.items() if problem is None]
            return GenerationCapability(
                id=cid,
                label=label,
                available=bool(usable),
                engines=usable,
                reason=None if usable else "; ".join(p for p in problems.values() if p),
                detail=detail,
            )

        caps = [
            cap(
                "composition",
                "Compose a piece with separate instrument tracks",
                {"composer": arr},
                "X-Sample writes the notes (form, harmony, melodies, accompaniment) and renders "
                "each instrument by itself, so every instrument is its own editable track. "
                "Instrumental only.",
            ),
            cap(
                "music",
                "Generate music from a description",
                {"acestep": turbo},
                "ACE-Step writes new stereo audio from the description, with sung lyrics "
                "when lyrics are given.",
            ),
            cap(
                "instrument",
                "Generate or add instruments",
                {"acestep": base, "arranger": arr},
                "ACE-Step generates a new stem while listening to the recording; the arranger "
                "writes notes on the recording's analysed beats and chords.",
            ),
            cap(
                "vocals",
                "Generate vocals",
                {"acestep": base},
                "ACE-Step sings the lyrics as a separate stem over the recording (lead or "
                "background). It cannot keep or copy a particular singer's voice.",
            ),
            cap(
                "lyrics",
                "Write lyrics",
                {"acestep": lm},
                "ACE-Step's language model writes verses and choruses from a description.",
            ),
            cap(
                "transform",
                "Transform genre",
                {"acestep": turbo},
                "ACE-Step regenerates the recording in the described style; fidelity sets "
                "how many of its steps follow the original.",
            ),
            cap(
                "reference",
                "Follow a reference recording",
                {"acestep": turbo},
                "New music is generated conditioned on the reference audio itself.",
            ),
            GenerationCapability(
                id="separation",
                label="Separate stems for editing",
                available=False,
                engines=[],
                reason=SEPARATION_BLOCKER,
                detail="Blocked on licensing, not on technology.",
            ),
        ]
        return GenerationCapabilities(
            engines=engines,
            capabilities=caps,
            instruments=[
                InstrumentOut(id=k, label=str(v["label"])) for k, v in arranger.INSTRUMENTS.items()
            ],
            composer_instruments=[
                InstrumentOut(id=k, label=str(v["label"])) for k, v in composer.INSTRUMENTS.items()
            ],
            default_backend=device,
        )

    @api.post("/generation/brief", response_model=BriefOut, tags=["generation"])
    def read_brief(req: BriefRequest) -> dict[str, Any]:
        """Read a description with the keyword reader and plan the form it would get."""
        found = brief.interpret(req.text)
        spec = composer.Spec(
            title="-",
            style=found["style"],
            bpm=found["bpm"],
            tonic=found["tonic"],
            mode=found["mode"],
            duration_s=found["duration_s"],
            instruments=tuple(found["instruments"]) or ("piano",),
            seed=0,
        )
        made = composer.Composer(spec)
        return {
            **found,
            "sections": [f"{s.name} ({s.bars} bars)" for s in made.sections],
            "planned_duration_s": round(made.end, 1),
        }

    @api.get("/generation/estimate", response_model=Estimate, tags=["generation"])
    def estimate(
        task: Task,
        seconds: float,
        engine: Literal["acestep", "arranger", "composer"] = "acestep",
        backend: Literal["auto", "vulkan", "cpu"] = "auto",
    ) -> Estimate:
        dev = "cpu" if engine != "acestep" else backend_for(backend)
        key = timing_key(task, engine, dev)
        return Estimate(
            seconds=runtime.estimate_seconds(paths, key, max(1.0, seconds)),
            backend=dev,
            basis="measured" if key in runtime.read_timings(paths) else "default",
        )

    # --- generations ------------------------------------------------------------------------

    @api.post(
        "/project/generations", response_model=GenerationJob, status_code=202, tags=["generation"]
    )
    def start(req: GenerationRequest) -> GenerationJob:
        if req.task == "composition":
            raise ProjectError("Compositions are started with POST /project/compositions")
        root = svc.root()
        engine = req.engine or "acestep"
        if req.task != "instrument" and engine == "arranger":
            raise ProjectError("The arranger only writes instrument parts")
        problem = (
            runtime.arranger_problem(paths)
            if engine == "arranger"
            else runtime.acestep_problem(paths, need_base=req.task in ("instrument", "vocals"))
        )
        if problem is not None:
            raise ConflictError(problem)
        backend = "cpu" if engine == "arranger" else backend_for(req.backend)
        run_id = uuid.uuid4().hex
        params: dict[str, Any] = {
            "project_dir": str(root),
            "data_dir": str(state.settings.data_dir),
            "run_id": run_id,
            "task": req.task,
            "engine": engine,
            "backend": backend,
            "prompt": req.prompt.strip(),
            "lyrics": req.lyrics.strip(),
            "vocal_language": req.vocal_language,
            "fidelity": req.fidelity,
            "seed": req.seed if req.seed is not None else secrets.randbelow(2**31),
        }

        def source_of(source_id: str, what: str) -> tuple[Source, Any | None, int]:
            def get(r: Path, p: Project) -> tuple[Source, Any | None, int]:
                try:
                    s = p.source(source_id)
                except KeyError:
                    raise ProjectNotFoundError(f"The {what} is not in this project") from None
                if s.media is None or not (r / s.media.path).is_file():
                    raise ConflictError(f"The {what}'s working copy is missing; rebuild it first")
                return s.model_copy(deep=True), analysis_of(r, p, s), p.sample_rate

            return svc.read(get)

        rate = svc.view_required().sample_rate
        params["sample_rate"] = rate
        audio_seconds = req.duration_s
        label = ""

        def hints(analysis: Any | None) -> None:
            if analysis is None:
                return
            if 30 <= analysis.bpm <= 300:
                params["bpm"] = round(analysis.bpm)
            if analysis.key is not None:
                params["keyscale"] = f"{_KEYS[analysis.key.tonic]} {analysis.key.mode}"
            if analysis.meter and 2 <= analysis.meter <= 9:
                params["timesignature"] = str(analysis.meter)

        if req.task == "music":
            params["duration_s"] = req.duration_s
            label = "Music"
            if req.prompt.strip() == "":
                raise ProjectError("Describe the music to generate")
            if req.reference_source_id:
                ref, analysis, _ = source_of(req.reference_source_id, "reference")
                assert ref.media is not None
                if os.environ.get("XSAMPLE_ACE_CPU_HOME") and req.backend != "vulkan":
                    params["backend"] = "cpu"
                    params["cpu_cover"] = True
                params["reference_source_id"] = ref.id
                params["reference_media_path"] = ref.media.path
                audio_seconds = min(req.duration_s, ref.media.frames / rate)
                params["duration_s"] = max(5.0, audio_seconds)
                hints(analysis)
                if req.protect_edges and params["lyrics"]:
                    margins = window(ref.id, params["duration_s"])
                    if margins is None:
                        raise ProjectError(
                            "Analyze the sample first or turn off the intro/outro guide"
                        )
                    params["song_window"] = margins.model_dump()
                label = "Music after a reference"
        else:
            if not req.source_id:
                raise ProjectError("Choose the recording to work on")
            src, analysis, _ = source_of(req.source_id, "recording")
            assert src.media is not None
            audio_seconds = src.media.frames / rate
            if engine == "acestep" and audio_seconds > generation_job.MAX_ACESTEP_SECONDS:
                raise ProjectError(
                    f"The recording is {audio_seconds / 60:.1f} minutes long; ACE-Step handles "
                    f"up to {generation_job.MAX_ACESTEP_SECONDS / 60:.0f} minutes at once"
                )
            params.update(
                {
                    "source_id": src.id,
                    "media_path": src.media.path,
                    "source_frames": src.media.frames,
                    "source_rms": src.media.rms,
                }
            )
            hints(analysis)
            if req.task == "instrument":
                if req.instrument not in arranger.INSTRUMENTS:
                    raise ProjectError("Choose an instrument")
                params["instrument"] = req.instrument
                label = str(arranger.INSTRUMENTS[req.instrument]["label"])
                if engine == "arranger":
                    if analysis is None:
                        raise ConflictError(
                            "Analyze this recording first: the arranger writes the part from "
                            "its beats, chords and key"
                        )
                    context = {
                        "sample_rate": rate,
                        "frames": src.media.frames,
                        "bpm": analysis.bpm,
                        "meter": analysis.meter,
                        "beats": analysis.beats,
                        "downbeats": analysis.downbeats,
                        "chords": [
                            {"start": c.start, "end": c.end, "root": c.root, "quality": c.quality}
                            for c in analysis.chords
                        ],
                        "key_tonic": analysis.key.tonic if analysis.key else None,
                        "key_mode": analysis.key.mode if analysis.key else None,
                    }
                    folder = generation_job.take_dir(root, run_id)
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "context.json").write_text(json.dumps(context), "utf-8")
                    params["context_path"] = f"{generation_job.GENERATED}/{run_id}/context.json"
            elif req.task == "vocals":
                if not req.lyrics.strip():
                    raise ProjectError("Write or generate the lyrics to sing first")
                if req.protect_edges:
                    if (
                        os.environ.get("XSAMPLE_ACE_CPU_HOME")
                        and req.backend != "vulkan"
                        and req.vocal_kind == "lead"
                    ):
                        params["backend"] = "cpu"
                        params["cpu_cover"] = True
                    margins = window(src.id, audio_seconds)
                    if margins is None:
                        raise ProjectError("Analyze the recording first to guide the lead")
                    params["song_window"] = margins.model_dump()
                params["vocal_kind"] = req.vocal_kind
                label = "Background vocals" if req.vocal_kind == "backing" else "Lead vocals"
            else:
                if not req.prompt.strip():
                    raise ProjectError("Describe the genre or style to transform into")
                label = "Transformed: " + req.prompt.strip()[:40]
        params["title"] = f"{label} ({'arranger' if engine == 'arranger' else 'ACE-Step'})"
        try:
            job = state.jobs.submit("generate_audio", params)
        except JobRejectedError as exc:
            shutil.rmtree(generation_job.take_dir(root, run_id), ignore_errors=True)
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = runtime.estimate_seconds(
            paths, timing_key(req.task, engine, backend), audio_seconds
        )
        return view(job.snapshot())

    @api.post(
        "/project/compositions", response_model=GenerationJob, status_code=202, tags=["generation"]
    )
    def compose(req: CompositionRequest) -> GenerationJob:
        """Write and render a structured composition as a take with one file per instrument."""
        root = svc.root()
        problem = runtime.arranger_problem(paths)
        if problem is not None:
            raise ConflictError(problem)
        found = brief.interpret(req.description)
        tonic, mode = found["tonic"], found["mode"]
        if req.key:
            key = brief.parse_key(req.key)
            if key is None:
                raise ProjectError("Write the key like 'D minor' or 'Bb major'")
            tonic, mode = key
        style = req.style or found["style"]
        key_name = f"{composer.KEY_NAMES[tonic]} {mode}"
        spec = composer.Spec(
            title=(req.title or f"{found['genre'] or style} in {key_name}").strip()[:100],
            style=style,
            bpm=req.bpm if req.bpm is not None else found["bpm"],
            tonic=tonic,
            mode=mode,
            duration_s=req.duration_s if req.duration_s is not None else found["duration_s"],
            instruments=tuple(req.instruments or found["instruments"]),
            seed=req.seed if req.seed is not None else secrets.randbelow(2**31),
            form=req.form,
        )
        try:
            spec.check()
        except composer.CompositionError as exc:
            raise ProjectError(str(exc)) from exc
        if req.focus == "vocal" and spec.form != "song":
            raise ProjectError("A vocal focus needs the song form (sections that are sung)")
        vocal_focus = req.focus == "vocal"
        # Only instruments the piece has (the brief may choose them); the rest is ignored.
        renderers = {k: v for k, v in req.renderers.items() if k in spec.instruments}
        for renderer in renderers.values():
            if renderer == "soundfont":
                continue
            missing = instruments.problem(instruments.InstrumentPaths(paths.data_dir), renderer)
            if missing is not None:
                raise ConflictError(missing)
        run_id = uuid.uuid4().hex
        params: dict[str, Any] = {
            "project_dir": str(root),
            "data_dir": str(state.settings.data_dir),
            "run_id": run_id,
            "prompt": req.description.strip(),
            "sample_rate": svc.view_required().sample_rate,
            "title": spec.title,
            "style": spec.style,
            "bpm": spec.bpm,
            "tonic": spec.tonic,
            "mode": spec.mode,
            "duration_s": spec.duration_s,
            "instruments": list(spec.instruments),
            "seed": spec.seed,
            "form": spec.form,
            "performance": "phrased" if vocal_focus else req.performance,
            "focus": "vocal" if vocal_focus else "instrumental",
            "renderers": renderers,
        }
        try:
            job = state.jobs.submit("compose_music", params)
        except JobRejectedError as exc:
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = runtime.estimate_seconds(
            paths, compose_job.TIMING_KEY, spec.duration_s
        ) * max(1.0, len(spec.instruments) / 4)
        return view(job.snapshot())

    def _compositions(root: Path, p: Project) -> dict[str, dict[str, Any]]:
        """Composition id -> its parts as they are on the timeline (one source per part)."""
        found: dict[str, dict[str, Any]] = {}
        for s in p.sources:
            gen = s.generation or {}
            if gen.get("task") not in ("composition", "composition_revision") or not gen.get(
                "part"
            ):
                continue
            tracks = sorted({c.track_id for c in p.clips if c.source_id == s.id})
            if not tracks:
                continue  # an earlier version, kept for undo
            comp = str(gen.get("composition_id") or gen.get("id"))
            entry = found.setdefault(comp, {"parts": [], "run_ids": set()})
            entry["parts"].append({
                "source_id": s.id, "slug": str(gen["part"]),
                "name": str(gen.get("part_name") or Path(s.original_name).stem),
                "run_id": str(gen.get("id")), "track_ids": tracks,
                "created_at": str(gen.get("created_at", "")),
            })  # fmt: skip
        return found

    def _score_path(root: Path, run_id: str) -> Path:
        path = generation_job.take_dir(root, run_id) / compose_job.SCORE
        if not path.is_file():
            raise ConflictError(
                "The score of this piece is no longer in the project (its take was discarded)"
            )
        return path

    @api.get("/project/compositions", response_model=list[CompositionInfo], tags=["generation"])
    def list_compositions() -> list[CompositionInfo]:
        def build(root: Path, p: Project) -> list[CompositionInfo]:
            out = []
            for comp, entry in _compositions(root, p).items():
                newest = max(entry["parts"], key=lambda x: x["created_at"])
                try:
                    score = json.loads(_score_path(root, newest["run_id"]).read_text("utf-8"))
                except (ConflictError, OSError, ValueError):
                    score = {}
                used = {x["slug"] for x in entry["parts"]}
                out.append(CompositionInfo(
                    composition_id=comp,
                    title=str((score.get("spec") or {}).get("title") or "Composition"),
                    key=score.get("key"), bpm=score.get("bpm"),
                    sections=[{"index": i, "name": s["name"], "start_s": s["start_s"],
                               "end_s": s["end_s"], "role": s.get("role"),
                               "sung": s.get("role") in vocals_mod.SINGABLE}
                              for i, s in enumerate(score.get("sections") or [])],
                    lyrics_template=vocals_mod.template(score.get("sections") or []),
                    parts=[CompositionPart(**{k: v for k, v in x.items() if k != "created_at"})
                           for x in entry["parts"]],
                    instruments_available=[i for i in composer.INSTRUMENTS if i not in used],
                ))  # fmt: skip
            return out

        return svc.read(build)

    @api.post(
        "/project/compositions/revise",
        response_model=GenerationJob,
        status_code=202,
        tags=["generation"],
    )
    def revise(req: RevisionRequest) -> GenerationJob:
        """A new version of one part, another instrument in its place, or an added instrument.
        The result is a take: nothing in the project changes until it is accepted."""
        problem = runtime.arranger_problem(paths)
        if problem is not None:
            raise ConflictError(problem)

        def plan(root: Path, p: Project) -> dict[str, Any]:
            try:
                source = p.source(req.source_id)
            except KeyError:
                raise ProjectNotFoundError("That part is not in this project") from None
            gen = source.generation or {}
            if gen.get("task") not in ("composition", "composition_revision"):
                raise ProjectError("Only parts of a Structured Composition can be revised")
            comp = str(gen.get("composition_id") or gen.get("id"))
            entry = _compositions(root, p).get(comp)
            if entry is None or not any(x["source_id"] == source.id for x in entry["parts"]):
                raise ConflictError("That part is no longer on the timeline")
            if req.action == "add":
                if not req.instrument:
                    raise ProjectError("Choose the instrument to add")
                base_run = max(entry["parts"], key=lambda x: x["created_at"])["run_id"]
            else:
                base_run = str(gen.get("id"))
            if req.action == "replace" and not req.instrument:
                raise ProjectError("Choose the instrument that should play this part")
            if req.instrument is not None and req.instrument not in composer.INSTRUMENTS:
                raise ProjectError("Choose an instrument from: " + ", ".join(composer.INSTRUMENTS))
            if req.action != "regenerate" and req.sections:
                raise ProjectError("Only a new version of a part can be limited to sections")
            score_path = _score_path(root, base_run)
            first = (
                json.loads(
                    (generation_job.take_dir(root, comp) / generation_job.TAKE_META).read_text(
                        "utf-8"
                    )
                )
                if (generation_job.take_dir(root, comp) / generation_job.TAKE_META).is_file()
                else {}
            )
            trim = float(((first.get("composition") or {}).get("common_trim_db")) or 0.0)
            context = []
            for x in entry["parts"]:
                if req.action != "add" and x["source_id"] == source.id:
                    continue
                media = p.source(x["source_id"]).media
                if media is not None:
                    context.append(media.path)
            starts = [c.timeline_start - c.source_in for c in p.clips
                      if any(c.source_id == x["source_id"] for x in entry["parts"])]  # fmt: skip
            slug = str(gen["part"]) if req.action != "add" else str(req.instrument)
            return {
                "action": req.action,
                "slug": slug,
                "new_slug": req.instrument if req.action == "replace" else None,
                "variation": secrets.randbelow(9999) + 1,
                "sections": sorted(set(req.sections)),
                "base_score": score_path.relative_to(root).as_posix(),
                "context": context[:16],
                "common_trim_db": max(-60.0, min(0.0, trim)),
                "composition_id": comp,
                "replaces_source_id": source.id if req.action != "add" else None,
                "place_at": max(0, min(starts)) if starts else 0,
                "title": str(gen.get("title") or "Composition"),
            }

        rev = svc.read(plan)
        base = json.loads((svc.root() / rev["base_score"]).read_text("utf-8"))
        title = rev.pop("title")
        try:
            from xsample.generation import revise as revise_mod

            spec, _target = revise_mod.revised_spec(
                revise_mod.spec_of(base), rev["action"], rev["slug"], rev["new_slug"],
                rev["variation"],
            )  # fmt: skip
        except composer.CompositionError as exc:
            raise ProjectError(str(exc)) from exc
        run_id = uuid.uuid4().hex
        params: dict[str, Any] = {
            "project_dir": str(svc.root()),
            "data_dir": str(state.settings.data_dir),
            "run_id": run_id,
            "task": "composition_revision",
            "prompt": "",
            "sample_rate": svc.view_required().sample_rate,
            "title": title[:120],
            "style": spec.style,
            "bpm": spec.bpm,
            "tonic": spec.tonic,
            "mode": spec.mode,
            "duration_s": spec.duration_s,
            "instruments": list(spec.instruments),
            "seed": spec.seed,
            "revision": rev,
        }
        try:
            job = state.jobs.submit("compose_music", params)
        except JobRejectedError as exc:
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = runtime.estimate_seconds(
            paths, compose_job.TIMING_KEY, spec.duration_s
        ) / max(1, len(spec.instruments))
        return view(job.snapshot())

    state.actions["revise"] = revise

    def _has_full_score(root: Path, run_id: str) -> bool:
        """The take's score holds every part of the piece (not a one-part revision)."""
        try:
            score = json.loads(_score_path(root, run_id).read_text("utf-8"))
        except (ConflictError, OSError, ValueError):
            return False
        return "revision_of" not in score

    @api.post(
        "/project/compositions/arrange",
        response_model=GenerationJob,
        status_code=202,
        tags=["generation"],
    )
    def arrange(req: ArrangementRequest) -> GenerationJob:
        """A vocal-first or instrumental arrangement of the whole piece, as a take; accepting it
        replaces each instrument part (the previous versions stay for undo)."""
        problem = runtime.arranger_problem(paths)
        if problem is not None:
            raise ConflictError(problem)

        def plan(root: Path, p: Project) -> dict[str, Any]:
            try:
                source = p.source(req.source_id)
            except KeyError:
                raise ProjectNotFoundError("That part is not in this project") from None
            gen = source.generation or {}
            if gen.get("task") not in ("composition", "composition_revision"):
                raise ProjectError("Only a Structured Composition can be arranged")
            comp = str(gen.get("composition_id") or gen.get("id"))
            entry = _compositions(root, p).get(comp)
            if entry is None:
                raise ConflictError("That piece is no longer on the timeline")
            ordered = sorted(entry["parts"], key=lambda x: x["created_at"])
            newest = {x["slug"]: x for x in ordered}  # the version of each part on the timeline
            full = [x["run_id"] for x in ordered if _has_full_score(root, x["run_id"])]
            score_path = _score_path(root, full[-1] if full else comp)
            meta_file = generation_job.take_dir(root, comp) / generation_job.TAKE_META
            first = json.loads(meta_file.read_text("utf-8")) if meta_file.is_file() else {}
            trim = float(((first.get("composition") or {}).get("common_trim_db")) or 0.0)
            starts = [
                c.timeline_start - c.source_in
                for c in p.clips
                if any(c.source_id == x["source_id"] for x in entry["parts"])
            ]
            place_at = max(0, min(starts)) if starts else 0
            leads = [
                s
                for s in p.sources
                if ((s.generation or {}).get("composition") or {}).get("composition_id") == comp
                and (s.generation or {}).get("vocal_kind") == "lead"
                and s.media is not None
                and any(c.source_id == s.id for c in p.clips)
            ]
            lead_media, offset = None, 0.0
            if leads and req.mode == "vocal":
                lead = max(leads, key=lambda s: str((s.generation or {}).get("created_at")))
                assert lead.media is not None
                lead_media = str(root / lead.media.path)
                clip = min(
                    (c for c in p.clips if c.source_id == lead.id), key=lambda c: c.timeline_start
                )
                offset = max(0.0, (clip.timeline_start - clip.source_in - place_at) / p.sample_rate)
            previous: dict[str, Any] = {}
            for x in reversed(ordered):
                meta_path = generation_job.take_dir(root, x["run_id"]) / generation_job.TAKE_META
                try:
                    taken = json.loads(meta_path.read_text("utf-8"))
                except (OSError, ValueError):
                    continue
                previous = dict((taken.get("arrangement") or {}).get("settings") or {})
                if previous:
                    break
            return {
                "previous": previous,
                "base_score": score_path.relative_to(root).as_posix(),
                "composition_id": comp,
                "replaces": {slug: x["source_id"] for slug, x in newest.items()},
                "place_at": place_at,
                "common_trim_db": max(-60.0, min(0.0, trim)),
                "lead_media": lead_media,
                "lead_offset_s": round(offset, 4),
                "lyrics": p.lyrics or "",
                "title": str(gen.get("title") or "Composition"),
            }

        a = svc.read(plan)
        previous = a.pop("previous")

        def setting(name: str, default: Any) -> Any:
            given = getattr(req, name)
            return given if given is not None else previous.get(name, default)

        chosen: dict[str, Any] = {
            "piano_under_voice": float(setting("piano_under_voice", 0.5)),
            "violin_under_voice": str(setting("violin_under_voice", "sustain")),
            "violin_answers": bool(setting("violin_answers", True)),
            "reduce_melody_sections": list(setting("reduce_melody_sections", [])),
            "vocal_front": float(setting("vocal_front", 0.5)),
        }
        base = json.loads((svc.root() / a["base_score"]).read_text("utf-8"))
        names = {str(s["name"]) for s in base.get("sections") or []}
        unknown = [n for n in chosen["reduce_melody_sections"] if n not in names]
        if unknown:
            raise ProjectError("The piece has no section called " + ", ".join(unknown))
        renderers = req.renderers if req.renderers is not None else base.get("renderers") or {}
        for renderer in renderers.values():
            if renderer != "soundfont":
                missing = instruments.problem(instruments.InstrumentPaths(paths.data_dir), renderer)
                if missing is not None:
                    raise ConflictError(missing)
        from xsample.generation import revise as revise_mod

        spec = revise_mod.spec_of(base)
        title = a.pop("title")
        params: dict[str, Any] = {
            "project_dir": str(svc.root()),
            "data_dir": str(state.settings.data_dir),
            "run_id": uuid.uuid4().hex,
            "task": "composition_revision",
            "prompt": "",
            "sample_rate": svc.view_required().sample_rate,
            "title": title[:120],
            "style": spec.style,
            "bpm": spec.bpm,
            "tonic": spec.tonic,
            "mode": spec.mode,
            "duration_s": spec.duration_s,
            "instruments": list(spec.instruments),
            "seed": spec.seed,
            "form": spec.form,
            "arrangement": {
                **a,
                "mode": req.mode,
                **chosen,
                "renderers": dict(renderers),
                # Older scores do not record it; the performance layer leaves a decision.
                "performance": base.get("performance")
                or (
                    "phrased"
                    if any("performance layer" in str(d) for d in base.get("decisions") or [])
                    else "composer"
                ),
            },
        }
        try:
            job = state.jobs.submit("compose_music", params)
        except JobRejectedError as exc:
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = runtime.estimate_seconds(
            paths, compose_job.TIMING_KEY, spec.duration_s
        ) * max(1.0, len(spec.instruments) / 2)
        return view(job.snapshot())

    state.actions["arrange"] = arrange

    @api.post(
        "/project/compositions/vocals",
        response_model=GenerationJob,
        status_code=202,
        tags=["generation"],
    )
    def sing(req: VocalRequest) -> GenerationJob:
        """A lead vocal or harmonies sung by ACE-Step over a composition, or a harmony written
        from the lead, on its own track once accepted. The instrumental parts are not changed."""
        dsp = req.vocal_kind == "harmony"
        problem = None if dsp else runtime.acestep_problem(paths, need_base=True)
        if problem is not None:
            raise ConflictError(problem)

        def plan(root: Path, p: Project) -> dict[str, Any]:
            try:
                source = p.source(req.source_id)
            except KeyError:
                raise ProjectNotFoundError("That part is not in this project") from None
            gen = source.generation or {}
            if gen.get("task") not in ("composition", "composition_revision"):
                raise ProjectError("Vocals are sung over a Structured Composition")
            comp = str(gen.get("composition_id") or gen.get("id"))
            entry = _compositions(root, p).get(comp)
            if entry is None:
                raise ConflictError("That piece is no longer on the timeline")
            newest = max(entry["parts"], key=lambda x: x["created_at"])
            score = json.loads(_score_path(root, newest["run_id"]).read_text("utf-8"))
            meta_file = generation_job.take_dir(root, comp) / generation_job.TAKE_META
            first = json.loads(meta_file.read_text("utf-8")) if meta_file.is_file() else {}
            trim = float(((first.get("composition") or {}).get("common_trim_db")) or 0.0)
            context = [p.source(x["source_id"]).media for x in entry["parts"]]
            if req.vocal_kind == "backing":
                # Harmonies are sung against the lead as well as the band.
                context += [
                    s.media for s in p.sources
                    if ((s.generation or {}).get("composition") or {}).get("composition_id") == comp
                    and (s.generation or {}).get("vocal_kind") == "lead"
                    and any(c.source_id == s.id for c in p.clips)
                ]  # fmt: skip
            starts = [c.timeline_start - c.source_in for c in p.clips
                      if any(c.source_id == x["source_id"] for x in entry["parts"])]  # fmt: skip
            lead_media = None
            if dsp:
                leads = [
                    s for s in p.sources
                    if ((s.generation or {}).get("composition") or {}).get("composition_id") == comp
                    and (s.generation or {}).get("vocal_kind") == "lead"
                    and any(c.source_id == s.id for c in p.clips) and s.media is not None
                ]  # fmt: skip
                if not leads:
                    raise ConflictError("Accept a lead vocal for this piece first")
                newest_lead = max(leads, key=lambda s: str((s.generation or {}).get("created_at")))
                assert newest_lead.media is not None
                lead_media = newest_lead.media.path
            return {
                "lead_media": lead_media,
                "composition_id": comp,
                "context": [m.path for m in context if m is not None][:16],
                "sections": score["sections"],
                "style": str(score.get("style") or score["spec"]["style"]),
                "tonic": int(score["spec"]["tonic"]),
                "mode": str(score["spec"]["mode"]),
                "voice": req.voice,
                "place_at": max(0, min(starts)) if starts else 0,
                "common_trim_db": max(-60.0, min(0.0, trim)),
                "bpm": round(float(score["bpm"])),
                "key": str(score["key"]),
                "title": str(gen.get("title") or score["spec"].get("title") or "Composition"),
                "seconds": float(score["total_s"]),
            }

        info = svc.read(plan)
        try:
            placed = vocals_mod.place(req.lyrics, info["sections"])
        except vocals_mod.LyricsError as exc:
            raise ProjectError(str(exc)) from exc
        root = svc.root()
        run_id = uuid.uuid4().hex
        backend = "cpu" if dsp else backend_for(req.backend)
        label = {"backing": "Harmonies", "harmony": "Harmony"}.get(req.vocal_kind, "Lead vocal")
        lead_media = info.pop("lead_media")
        params: dict[str, Any] = {
            "project_dir": str(root),
            "data_dir": str(state.settings.data_dir),
            "run_id": run_id,
            "task": "vocals",
            "engine": "harmonizer" if dsp else "acestep",
            "backend": backend,
            "title": label,
            "prompt": req.prompt.strip(),
            "lyrics": vocals_mod.stored_lyrics(placed),
            "vocal_language": "en",
            "vocal_kind": req.vocal_kind,
            "fidelity": 0.8,
            "seed": req.seed if req.seed is not None else secrets.randbelow(2**31),
            "sample_rate": svc.view_required().sample_rate,
            "bpm": info.pop("bpm"),
            "keyscale": info.pop("key"),
            "timesignature": "4",
        }
        seconds = info.pop("seconds")
        info.pop("title")
        params["composition"] = info
        if dsp:
            params.update({"media_path": lead_media, "harmony_above": req.harmony == "above",
                           "harmony_sections": req.sections, "title": "Harmony"})  # fmt: skip
        try:
            job = state.jobs.submit("generate_audio", params)
        except JobRejectedError as exc:
            shutil.rmtree(generation_job.take_dir(root, run_id), ignore_errors=True)
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = (
            max(5.0, seconds * 0.15) if dsp
            else runtime.estimate_seconds(paths, timing_key("vocals", "acestep", backend), seconds)
        )  # fmt: skip
        return view(job.snapshot())

    state.actions["sing"] = sing
    state.actions["compositions"] = list_compositions

    @api.get("/project/generations", response_model=Generations, tags=["generation"])
    def list_generations() -> Generations:
        root = svc.root()
        takes = []
        folder = root / generation_job.GENERATED
        if folder.is_dir():
            for child in folder.iterdir():
                meta = _take_meta(child) if child.is_dir() else None
                if meta is not None:
                    takes.append(meta)
        takes.sort(key=lambda t: str(t.get("created_at", "")), reverse=True)
        return Generations(takes=takes, jobs=generation_jobs(root))

    def take_folder(run_id: str) -> tuple[Path, dict[str, Any]]:
        if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ProjectNotFoundError("Take not found")
        folder = generation_job.take_dir(svc.root(), run_id)
        meta = _take_meta(folder)
        if meta is None:
            raise ProjectNotFoundError("Take not found")
        return folder, meta

    @api.get("/project/generations/{run_id}/audio", tags=["generation"])
    def take_audio(run_id: str) -> FileResponse:
        folder, _ = take_folder(run_id)
        return FileResponse(
            folder / generation_job.TAKE_AUDIO,
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    @api.post(
        "/project/generations/{run_id}/accept",
        response_model=schemas.JobOut,
        status_code=202,
        tags=["generation"],
    )
    def accept(run_id: str, req: AcceptRequest | None = None) -> dict[str, Any]:
        """Import the take as a source on its own track (an `import_audio` job)."""
        folder, meta = take_folder(run_id)
        root = svc.root()
        at = req.at if req is not None and req.at is not None else None
        if at is None and meta.get("place_at") is not None:
            at = int(meta["place_at"])  # vocals over a composition start where the piece does
        if at is None:
            parent = meta.get("source_id")

            def where(_: Path, p: Project) -> int:
                starts = [
                    c.timeline_start - c.source_in
                    for c in p.clips
                    if c.source_id == parent and c.timeline_start >= c.source_in
                ]
                return min(starts) if starts and meta.get("task") != "music" else 0

            at = svc.read(where)
        title = str((req.track_name if req is not None else None) or meta.get("title") or "Take")
        keep = (
            "id",
            "task",
            "engine",
            "model",
            "prompt",
            "instrument",
            "vocal_kind",
            "fidelity",
            "fidelity_mapping",
            "seed",
            "device",
            "source_id",
            "reference_source_id",
            "measurements",
            "similarity_to_source",
            "created_at",
            "notes",
            "composition",
            "vocal_measurements",
        )
        described = {k: meta[k] for k in keep if k in meta}
        rate = svc.view_required().sample_rate
        # A composition goes in as one track per instrument, in the order of the score.
        items: list[tuple[Path, str, dict[str, Any]]] = []
        comp = meta.get("composition") or {}
        for part in meta.get("parts") or []:
            try:
                file = layout.resolve_inside(folder, str(part["file"]))
            except ValueError:
                raise ConflictError("This take lists a file outside its own folder") from None
            if not file.is_file():
                raise ConflictError(f"The {part['name']} track of this take is missing")
            about = {
                **described,
                "part": part["slug"],
                "part_name": part["name"],
                "composition_id": (meta.get("revision") or {}).get("composition_id") or meta["id"],
                "composition": {k: comp.get(k) for k in ("bpm", "key", "meter", "style", "bars")},
                "measurements": part.get("measurements"),
                "mix": {k: part.get(k) for k in ("gain_db", "pan", "reverb_send", "highpass_hz")},
            }
            items.append((file, str(part["name"]), about))
        if not items:
            items.append((folder / generation_job.TAKE_AUDIO, title, described))
        revision = meta.get("revision") if meta.get("task") == "composition_revision" else None
        replaces: str | None = None
        # An arrangement replaces each instrument's part with its own new version.
        per_part: dict[str, str] = dict((revision or {}).get("replaces") or {})
        if revision is not None:
            replaces = revision.get("replaces_source_id")
            wanted = [replaces] if replaces is not None else list(per_part.values())
            on_timeline = svc.read(lambda _r, p: {c.source_id for c in p.clips})
            if any(w not in on_timeline for w in wanted):
                raise ConflictError(
                    "The part this version replaces is no longer on the timeline; "
                    "its take can still be listened to"
                )
            if req is None or req.at is None:
                at = int(revision.get("place_at") or 0)
        imports: list[dict[str, Any]] = []
        for file, name, about in items:
            dest = svc.new_incoming_path(".wav")
            shutil.copyfile(file, dest)
            item: dict[str, Any] = {
                "project_dir": str(root),
                "incoming_path": str(dest),
                "original_name": f"{layout.safe_stem(name, 'take')}.wav",
                "sample_rate": rate,
                "channels": "keep",
                "origin": "generated",
                "generation": about,
                "place_at": at,
                "track_name": name[:120],
            }
            target = per_part.get(str(about.get("part"))) if per_part else replaces
            if target is not None:
                item["replace_source_id"] = target
                if revision is not None and revision.get("action") != "replace":
                    item["track_name"] = None  # a new version keeps the track's name
            imports.append(item)
        try:
            job = state.jobs.submit("import_audio", {**imports[0], "chain": imports[1:]})
        except JobRejectedError as exc:
            for item in imports:
                Path(item["incoming_path"]).unlink(missing_ok=True)
            raise ConflictError(str(exc)) from exc
        meta["accepted_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        (folder / generation_job.TAKE_META).write_text(json.dumps(meta, indent=1), "utf-8")
        return job.snapshot()

    state.actions["accept"] = accept

    @api.delete("/project/generations/{run_id}", status_code=204, tags=["generation"])
    def discard(run_id: str) -> None:
        folder, _ = take_folder(run_id)
        shutil.rmtree(folder, ignore_errors=True)

    @api.get("/generation/jobs/{job_id}", response_model=GenerationJob, tags=["generation"])
    def job_status(job_id: str) -> GenerationJob:
        try:
            snap = state.jobs.get(job_id)
        except JobNotFoundError:
            raise ProjectNotFoundError("Job not found") from None
        if snap["kind"] not in GENERATION_KINDS:
            raise ProjectNotFoundError("Job not found")
        return view(snap)

    @api.post("/generation/jobs/{job_id}/cancel", response_model=GenerationJob, tags=["generation"])
    def cancel(job_id: str) -> GenerationJob:
        job_status(job_id)
        return view(state.jobs.cancel(job_id))

    # --- lyrics -----------------------------------------------------------------------------

    @api.post(
        "/generation/lyrics", response_model=GenerationJob, status_code=202, tags=["generation"]
    )
    def write_lyrics(req: LyricsRequest) -> GenerationJob:
        problem = runtime.acestep_problem(paths, need_lm=True)
        if problem is not None:
            raise ConflictError(problem)
        backend = backend_for(req.backend)
        work = state.settings.data_dir / "work" / f"lyrics-{uuid.uuid4().hex}"
        prompt = req.prompt.strip()
        if req.direction == "worship":
            if req.worship_style not in songwriting.WORSHIP_STYLES:
                raise ProjectError(f"Unknown worship style '{req.worship_style}'")
            prompt = songwriting.lyric_prompt(
                style=req.worship_style, passage=req.passage, theme=req.theme, mood=req.mood,
                language=req.vocal_language, vocal_style=req.vocal_style,
                instruments=req.instruments,
            ) + f" {prompt}"  # fmt: skip
        try:
            job = state.jobs.submit(
                "write_lyrics",
                {
                    "data_dir": str(state.settings.data_dir),
                    "work_dir": str(work),
                    "prompt": prompt,
                    "vocal_language": req.vocal_language,
                    "backend": backend,
                    "inspired_by": req.passage.strip() if req.direction == "worship" else "",
                },
            )
        except JobRejectedError as exc:
            raise ConflictError(str(exc)) from exc
        estimates[job.id] = runtime.estimate_seconds(paths, f"lm:{backend}", 60.0)
        return view(job.snapshot())

    @api.get("/generation/songwriting", response_model=SongwritingOptions, tags=["generation"])
    def songwriting_options() -> SongwritingOptions:
        """The optional songwriting directions Create offers for lyrics."""
        return SongwritingOptions(
            directions=songwriting.DIRECTIONS,
            worship_styles={k: str(v["label"]) for k, v in songwriting.WORSHIP_STYLES.items()},
            passages={k: v["theme"] for k, v in songwriting.PASSAGES.items()},
        )

    @api.post("/generation/prosody", tags=["generation"])
    def check_prosody(req: LyricsText) -> list[prosody.Line]:
        path = state.settings.data_dir / "dictionaries/cmudict-7479086/cmudict.dict"
        if not path.is_file() or not (sounds := prosody.dictionary(path, path.stat().st_mtime_ns)):
            raise ConflictError("Verified CMUdict English dictionary is not installed")
        return prosody.scan(req.text, sounds)

    @api.put("/project/lyrics", response_model=ProjectView, tags=["generation"])
    def save_lyrics(req: LyricsText) -> ProjectView:
        return svc.set_lyrics(req.text)

    return api
