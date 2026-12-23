"""Allow-listed job kinds, their parameter schemas and resource estimates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MiB = 1024**2


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DetectParams(_Params):
    pass


class ProbeParams(_Params):
    backend: Literal["cpu", "directml", "vulkan"]
    device_id: int = Field(0, ge=0, le=7)
    force: bool = False


class SmokeParams(_Params):
    backend: Literal["cpu", "directml"]
    seconds: float = Field(10.0, gt=0, le=600)
    chunk_samples: int = Field(65536, ge=1024, le=262144)
    strict: bool = True
    device_id: int = Field(0, ge=0, le=7)
    verify_every: int = Field(8, ge=1, le=1000)


class StepsParams(_Params):
    steps: int = Field(5, ge=1, le=1000)
    delay_s: float = Field(0.05, ge=0, le=5)


class CrashParams(_Params):
    exit_code: int = Field(3, ge=1, le=255)


class EmptyParams(_Params):
    pass


class AllocParams(_Params):
    megabytes: int = Field(ge=1, le=65536)


class ImportParams(_Params):
    project_dir: str
    incoming_path: str = ""
    original_name: str = Field(max_length=255)
    sample_rate: int = Field(ge=8000, le=192000)
    channels: Literal["keep", "mono", "stereo"] = "keep"
    origin: Literal["import", "recording", "separation", "generated"] = "import"
    device: str | None = None
    # A take accepted from `generate_audio`: what made it, where its clip goes and its name.
    generation: dict[str, Any] | None = None
    # Further imports to run after this one, in order (the parts of a composition): each is
    # the parameters of an `import_audio` job. The engine fills this in, never a client.
    chain: list[dict[str, Any]] = Field(default_factory=list, max_length=32)
    place_at: int = Field(0, ge=0)
    track_name: str | None = Field(None, max_length=120)
    # A new version of a composition part: the new source takes the place of this one in its
    # clips (the old source stays in the project). Set by the engine, never by a client.
    replace_source_id: str | None = Field(None, max_length=64)
    rebuild_source_id: str | None = None
    rebuild_stored_path: str | None = None


class ExportParams(_Params):
    project_dir: str
    kind: Literal["sample", "selection"]
    plan: dict[str, Any]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    name: str = Field(min_length=1, max_length=120)
    format: Literal["wav", "flac", "mp3"]
    subtype: Literal["PCM_16", "PCM_24", "FLOAT", "MP3_192", "MP3_320"]
    master_lufs: float | None = Field(default=None, ge=-30.0, le=-8.0)
    describe: dict[str, Any] = Field(default_factory=dict)


class ReferenceParams(_Params):
    project_dir: str
    reference_id: str = Field(pattern=r"^ref_[0-9a-f]{12}$")
    reference_path: str = Field(min_length=1, max_length=1000)
    name: str = Field(min_length=1, max_length=200)
    mix_plan: dict[str, Any]
    lead_plan: dict[str, Any] | None = None
    band_plan: dict[str, Any] | None = None
    end: int = Field(gt=0)
    lead_tracks: list[dict[str, Any]] = Field(default_factory=list, max_length=16)


class RecordParams(_Params):
    project_dir: str
    device_index: int = Field(ge=0)
    device_name: str = Field(min_length=1, max_length=300)
    kind: Literal["microphone", "loopback"]
    max_seconds: int = Field(ge=1, le=4 * 3600)


class VerifyParams(_Params):
    project_dir: str
    sources: list[dict[str, Any]]


class AnalyzeParams(_Params):
    project_dir: str
    source_id: str = Field(pattern=r"^src_[0-9a-f]{12}$")
    media_path: str = Field(min_length=1, max_length=300)
    media_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_rate: int = Field(ge=8000, le=192000)
    frames: int = Field(gt=0)
    # Set by the engine when the Beat This! exports are installed and verified.
    beat_model_dir: str | None = Field(None, min_length=1, max_length=400)
    beat_backend: Literal["cpu", "directml"] = "cpu"
    # Set by the engine when the PANNs tagger export is installed and verified.
    tagger_dir: str | None = Field(None, min_length=1, max_length=400)
    tagger_backend: Literal["cpu", "directml"] = "cpu"
    # Set by the engine when chord_engine is "crema" and the CREMA export is installed (CPU).
    chord_model_dir: str | None = Field(None, min_length=1, max_length=400)


class SeparateParams(_Params):
    project_dir: str
    # Chosen by the engine so a run's temporary folder is known before the worker starts
    # (the engine can remove it if the worker is killed).
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    source_id: str = Field(pattern=r"^src_[0-9a-f]{12}$")
    media_path: str = Field(min_length=1, max_length=300)
    media_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_rate: int = Field(ge=8000, le=192000)
    frames: int = Field(gt=0, le=500_000_000)
    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    purpose: Literal["local_edit", "research_eval", "publishing"] = "local_edit"
    backend: Literal["cpu", "directml"] = "cpu"
    overlap: float | None = Field(None, ge=0.0, le=0.75)
    # Only tests set this. Test doubles are not separation and are refused otherwise.
    allow_test_double: bool = False


class GenerateParams(_Params):
    """One generation (ADR-0025). Paths are project-relative; the engine fills them in."""

    project_dir: str
    data_dir: str
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    task: Literal["music", "instrument", "vocals", "transform"]
    engine: Literal["acestep", "arranger", "harmonizer"]
    backend: Literal["vulkan", "cpu"] = "vulkan"
    title: str = Field("", max_length=120)
    prompt: str = Field("", max_length=2000)
    lyrics: str = Field("", max_length=6000)
    vocal_language: str = Field("en", pattern=r"^[a-z]{2,8}$")
    instrument: str | None = Field(None, pattern=r"^[a-z]{3,12}$")
    vocal_kind: Literal["lead", "backing", "harmony"] | None = None
    # harmonizer (generation/harmony.py): a third above or below the lead, in these sections
    harmony_above: bool = True
    harmony_sections: list[str] = Field(default_factory=list, max_length=32)
    fidelity: float = Field(0.8, ge=0.1, le=1.0)
    seed: int = Field(ge=0, le=2**31 - 1)
    duration_s: float | None = Field(None, ge=5.0, le=480.0)
    sample_rate: int = Field(ge=8000, le=192000)
    source_id: str | None = Field(None, pattern=r"^src_[0-9a-f]{12}$")
    media_path: str | None = Field(None, max_length=300)
    source_frames: int | None = Field(None, gt=0)
    source_rms: float | None = Field(None, ge=0.0)
    reference_source_id: str | None = Field(None, pattern=r"^src_[0-9a-f]{12}$")
    song_window: dict[str, float | str] | None = None
    cpu_cover: bool = False
    reference_media_path: str | None = Field(None, max_length=300)
    context_path: str | None = Field(None, max_length=300)
    bpm: int | None = Field(None, ge=30, le=300)
    keyscale: str | None = Field(None, max_length=20)
    timesignature: str | None = Field(None, pattern=r"^[2-9]$")
    # Vocals over a Structured Composition (ADR-0029): the parts are mixed in the worker as
    # the backing, the lyrics are placed on the piece's sections.
    composition: VocalCompositionParams | None = None


class VocalCompositionParams(_Params):
    composition_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    context: list[str] = Field(min_length=1, max_length=16)  # project-relative part files
    sections: list[dict[str, Any]] = Field(min_length=1, max_length=256)
    style: str = Field(max_length=20)
    tonic: int = Field(ge=0, le=11)
    mode: Literal["minor", "major"]
    voice: Literal["female", "male", "any"] = "any"
    place_at: int = Field(0, ge=0)
    common_trim_db: float = Field(0.0, ge=-60.0, le=0.0)


GenerateParams.model_rebuild()


class RevisionParams(_Params):
    """What to change in a stored composition (`generation/revise.py`). The engine fills it in."""

    action: Literal["regenerate", "replace", "add"]
    slug: str = Field(pattern=r"^[a-z]{2,16}$")
    new_slug: str | None = Field(None, pattern=r"^[a-z]{2,16}$")
    variation: int = Field(ge=0, le=10_000)
    sections: list[int] = Field(default_factory=list, max_length=64)
    base_score: str = Field(min_length=1, max_length=300)
    context: list[str] = Field(default_factory=list, max_length=16)
    common_trim_db: float = Field(0.0, ge=-60.0, le=0.0)
    composition_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    replaces_source_id: str | None = Field(None, max_length=64)
    place_at: int = Field(0, ge=0)


class ArrangementParams(_Params):
    """A vocal-first or instrumental arrangement of a stored composition (ADR-0034)."""

    mode: Literal["vocal", "instrumental"] = "vocal"
    piano_under_voice: float = Field(0.5, ge=0.0, le=1.0)
    violin_under_voice: Literal["sustain", "silent", "as_written"] = "sustain"
    violin_answers: bool = True
    reduce_melody_sections: list[str] = Field(default_factory=list, max_length=16)
    vocal_front: float = Field(0.5, ge=0.0, le=1.0)
    renderers: dict[Literal["piano"], Literal["soundfont", "salamander"]] = Field(
        default_factory=dict
    )
    performance: Literal["composer", "phrased"] | None = None
    base_score: str = Field(min_length=1, max_length=300)
    composition_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    replaces: dict[str, str] = Field(default_factory=dict, max_length=16)
    place_at: int = Field(0, ge=0)
    common_trim_db: float = Field(0.0, ge=-60.0, le=0.0)
    lead_media: str | None = Field(None, max_length=600)
    lead_offset_s: float = Field(0.0, ge=0.0, le=600.0)
    lyrics: str = Field("", max_length=8000)


class ComposeParams(_Params):
    """One structured composition (ADR-0026): the score is written and rendered in the worker."""

    project_dir: str
    data_dir: str
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    task: Literal["composition", "composition_revision"] = "composition"
    engine: Literal["composer"] = "composer"
    # Set for a change to one instrument of an existing composition.
    revision: RevisionParams | None = None
    # Set for a new arrangement of an existing composition.
    arrangement: ArrangementParams | None = None
    backend: Literal["cpu"] = "cpu"
    title: str = Field(min_length=1, max_length=120)
    prompt: str = Field("", max_length=2000)
    style: Literal["ballad", "pop", "jazz", "ambient"]
    bpm: float = Field(ge=40.0, le=200.0)
    tonic: int = Field(ge=0, le=11)
    mode: Literal["minor", "major"]
    duration_s: float = Field(ge=10.0, le=600.0)
    instruments: list[str] = Field(min_length=1, max_length=9)
    seed: int = Field(ge=0, le=2**31 - 1)
    form: Literal["auto", "song"] = "auto"
    performance: Literal["composer", "phrased"] = "composer"
    # "vocal": arranged around the sung sections of the plan from the start (ADR-0034).
    focus: Literal["instrumental", "vocal"] = "instrumental"
    # Per instrument: the renderer to use when installed (generation/instruments.py).
    renderers: dict[Literal["piano"], Literal["soundfont", "salamander"]] = Field(
        default_factory=dict
    )
    sample_rate: int = Field(ge=8000, le=192000)


class TranscriptParams(_Params):
    data_dir: str
    media: str
    seconds: float = Field(gt=0, le=600)
    language: Literal["en", "pt"]


class LyricsParams(_Params):
    data_dir: str
    work_dir: str
    prompt: str = Field(min_length=1, max_length=4000)
    vocal_language: str = Field("en", pattern=r"^[a-z]{2,8}$")
    backend: Literal["vulkan", "cpu"] = "vulkan"
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    inspired_by: str = Field("", max_length=80)  # a passage, for the result's provenance


class AssistantParams(_Params):
    """One answer of the assistant's language model (ADR-0028). Prompt and schema are built
    by the engine from the open project; the model's output is checked again afterwards."""

    data_dir: str
    work_dir: str
    prompt: str = Field(min_length=1, max_length=60_000)
    schema_: dict[str, Any] = Field(alias="schema")
    backend: Literal["vulkan", "cpu"] = "vulkan"
    timeout_s: float = Field(240.0, ge=10.0, le=900.0)


GiB = 1024 * MiB
# ACE-Step through acestep.cpp (docs/GENERATION.md). One module is resident on the GPU at a
# time; the largest is the 1.6 GiB transformer plus its activations. The RAM limit is for the
# worker's child process, which holds a model in RAM while it is loaded (and all of it on CPU).
GENERATION_VRAM = int(3.5 * GiB)
GENERATION_RAM_LIMIT = 12 * GiB


def _generate_uses_gpu(p: BaseModel) -> bool:
    return getattr(p, "engine", "acestep") == "acestep" and getattr(p, "backend", "") == "vulkan"


def _generate_vram(p: BaseModel) -> int:
    return GENERATION_VRAM if _generate_uses_gpu(p) else 0


def _generate_ram(p: BaseModel) -> int:
    if getattr(p, "engine", "acestep") == "arranger":
        return 600 * MiB
    if getattr(p, "cpu_cover", False):
        return 12 * GiB
    return 4 * GiB if _generate_uses_gpu(p) else 8 * GiB


def _generate_timeout(p: BaseModel) -> float:
    # CPU generation with the base model runs many times slower than real time.
    seconds = float(getattr(p, "duration_s", None) or 0.0)
    frames, rate = getattr(p, "source_frames", None), getattr(p, "sample_rate", 48000)
    if frames:
        seconds = max(seconds, frames / rate)
    return min(6 * 3600.0, 900.0 + 40.0 * seconds)


# Tagger (PANNs MobileNetV1, 10 s windows), measured on the reference machine: ~48 MiB
# dedicated VRAM, process RSS 147 MiB (CPU) / 194 MiB (DirectML) for 10 min. With the beat
# model the job peak did not rise (the models run in turn); the RAM margin is kept anyway.
TAGGER_RAM = 300 * MiB
TAGGER_VRAM = 128 * MiB
# CREMA chord model (CPU only). Inference commits ~76 MiB per 10 min up to one 20480-frame
# run (~215 MiB; chord_model.CHUNK_FRAMES); HCQT features add ~11 MiB per 10 min.
CHORD_MODEL_RAM = 400 * MiB


def _beat_gpu(p: AnalyzeParams) -> bool:
    return p.beat_model_dir is not None and p.beat_backend == "directml"


def _tagger_gpu(p: AnalyzeParams) -> bool:
    return p.tagger_dir is not None and p.tagger_backend == "directml"


def _analyze_uses_gpu(p: BaseModel) -> bool:
    assert isinstance(p, AnalyzeParams)
    return _beat_gpu(p) or _tagger_gpu(p)


def _analyze_vram(p: BaseModel) -> int:
    assert isinstance(p, AnalyzeParams)
    # Measured peaks on the RX 5700 XT: beat model ~570 MiB dedicated (three 1500-frame
    # attention maps); tagger ~48 MiB. The models run one after the other.
    vram = 0
    if _beat_gpu(p):
        vram = 768 * MiB
    if _tagger_gpu(p):
        vram = max(vram, TAGGER_VRAM)
    return vram


def _analyze_ram(p: BaseModel) -> int:
    assert isinstance(p, AnalyzeParams)
    # Measured worker peak commit for 10 min: DSP 215 MiB, + model on CPU 1.06 GiB (the
    # 1500-frame attention arena), + DirectML 1.64 GiB (CPU reference session for the
    # parity check alongside the DirectML session). Flat with duration.
    base = 600 * MiB if p.beat_model_dir is None else (1900 if _beat_gpu(p) else 1300) * MiB
    return (
        base
        + (TAGGER_RAM if p.tagger_dir is not None else 0)
        + (CHORD_MODEL_RAM if p.chord_model_dir is not None else 0)
    )


def _separator_info(p: BaseModel) -> Any:
    from xsample.separation.builtin import default_registry
    from xsample.separation.registry import UnknownModel

    assert isinstance(p, SeparateParams)
    try:
        return default_registry().info(p.model_id)
    except UnknownModel:
        return None  # the worker rejects it with a clear message


def _separate_uses_gpu(p: BaseModel) -> bool:
    assert isinstance(p, SeparateParams)
    return p.backend == "directml"


def _separate_ram(p: BaseModel) -> int:
    from xsample.separation.job import estimate_ram_bytes

    info = _separator_info(p)
    return estimate_ram_bytes(info) if info is not None else 512 * MiB


def _separate_vram(p: BaseModel) -> int:
    info = _separator_info(p)
    return int(info.vram_bytes) if info is not None and _separate_uses_gpu(p) else 0


def _separate_timeout(p: BaseModel) -> float:
    # Generous: a CPU model may run several times slower than real time. A hung worker is
    # still killed, and the user can cancel at any time.
    assert isinstance(p, SeparateParams)
    return min(4 * 3600.0, 600.0 + 12.0 * p.frames / p.sample_rate)


def _separate_cancel_latency(p: BaseModel) -> float:
    info = _separator_info(p)
    return float(info.cancel_latency_s) if info is not None else 0.0


def _zero(_: BaseModel) -> int:
    return 0


def _smoke_vram(p: BaseModel) -> int:
    assert isinstance(p, SmokeParams)
    # input + hidden activations + output, float32, plus runtime overhead
    return p.chunk_samples * 4 * (2 + 16 + 2 + 2) + 64 * MiB if p.backend == "directml" else 0


def _smoke_ram(p: BaseModel) -> int:
    assert isinstance(p, SmokeParams)
    return 300 * MiB + p.chunk_samples * 4 * 64


def _alloc_ram(p: BaseModel) -> int:
    # Deliberately not estimated: the test exercises the hard worker memory limit.
    return 0


def _uses_gpu_backend(p: BaseModel) -> bool:
    return getattr(p, "backend", "cpu") != "cpu"


@dataclass(frozen=True)
class JobKind:
    params_model: type[_Params]
    uses_gpu: Callable[[BaseModel], bool]
    est_vram_bytes: Callable[[BaseModel], int] = _zero
    est_ram_bytes: Callable[[BaseModel], int] = _zero
    public: bool = True  # submittable through POST /api/jobs
    test_only: bool = False
    timeout_s: Callable[[BaseModel], float] | None = None
    # Extra seconds, on top of the engine's grace period, that a cancelled job of this
    # kind may need to reach its next cancellation check before it is killed.
    cancel_latency_s: Callable[[BaseModel], float] | None = None
    # Per-process memory limit of the worker (and its children) when the kind needs more than
    # the engine default; None keeps the default.
    memory_limit_bytes: int | None = None


KINDS: dict[str, JobKind] = {
    "detect_backends": JobKind(DetectParams, lambda _: False, public=False),
    "probe": JobKind(ProbeParams, _uses_gpu_backend, public=False),
    "smoke_inference": JobKind(SmokeParams, _uses_gpu_backend, _smoke_vram, _smoke_ram),
    "import_audio": JobKind(
        ImportParams,
        lambda _: False,
        est_ram_bytes=lambda _: 400 * MiB,
        public=False,
        timeout_s=lambda _: 4 * 3600.0,
    ),
    "export_audio": JobKind(
        ExportParams,
        lambda _: False,
        est_ram_bytes=lambda _: 300 * MiB,
        public=False,
        timeout_s=lambda _: 4 * 3600.0,
    ),
    "compare_reference": JobKind(
        ReferenceParams,
        lambda _: False,
        est_ram_bytes=lambda _: 400 * MiB,
        public=False,
        timeout_s=lambda _: 1800.0,
    ),
    "record_audio": JobKind(
        RecordParams,
        lambda _: False,
        est_ram_bytes=lambda _: 200 * MiB,
        public=False,
        timeout_s=lambda p: float(getattr(p, "max_seconds", 0)) + 120.0,
    ),
    "list_audio_devices": JobKind(DetectParams, lambda _: False, public=False),
    "verify_project": JobKind(
        VerifyParams,
        lambda _: False,
        est_ram_bytes=lambda _: 200 * MiB,
        public=False,
        timeout_s=lambda _: 4 * 3600.0,
    ),
    "analyze_audio": JobKind(
        AnalyzeParams,
        _analyze_uses_gpu,  # only the beat model may use DirectML; DSP is CPU-only
        est_vram_bytes=_analyze_vram,
        est_ram_bytes=_analyze_ram,
        public=False,
        timeout_s=lambda _: 4 * 3600.0,
    ),
    "separate_audio": JobKind(
        SeparateParams,
        _separate_uses_gpu,
        est_vram_bytes=_separate_vram,
        est_ram_bytes=_separate_ram,
        public=False,
        timeout_s=_separate_timeout,
        cancel_latency_s=_separate_cancel_latency,
    ),
    "generate_audio": JobKind(
        GenerateParams,
        _generate_uses_gpu,
        est_vram_bytes=_generate_vram,
        est_ram_bytes=_generate_ram,
        public=False,
        timeout_s=_generate_timeout,
        cancel_latency_s=lambda _: 3.0,
        memory_limit_bytes=GENERATION_RAM_LIMIT,
    ),
    "compose_music": JobKind(
        ComposeParams,
        lambda _: False,
        # FluidSynth holds the 31 MiB SoundFont; the parts are levelled and mixed in blocks.
        est_ram_bytes=lambda _: 600 * MiB,
        public=False,
        timeout_s=lambda p: 600.0 + 3.0 * float(getattr(p, "duration_s", 0.0)),
        cancel_latency_s=lambda _: 3.0,
    ),
    "transcribe_source": JobKind(
        TranscriptParams,
        lambda _: False,
        est_ram_bytes=lambda _: 3 * GiB,
        public=False,
        timeout_s=lambda _: 1800.0,
    ),
    "write_lyrics": JobKind(
        LyricsParams,
        _uses_gpu_backend,
        est_vram_bytes=lambda p: GENERATION_VRAM if _uses_gpu_backend(p) else 0,
        est_ram_bytes=lambda _: 4 * GiB,
        public=False,
        timeout_s=lambda _: 1800.0,
        cancel_latency_s=lambda _: 3.0,
        memory_limit_bytes=GENERATION_RAM_LIMIT,
    ),
    "assistant_plan": JobKind(
        AssistantParams,
        _uses_gpu_backend,
        # Qwen3-4B Q4_K_M: 2.4 GiB of weights plus a 6k-token context.
        est_vram_bytes=lambda p: 3 * GiB if _uses_gpu_backend(p) else 0,
        est_ram_bytes=lambda _: 4 * GiB,
        public=False,
        timeout_s=lambda p: float(getattr(p, "timeout_s", 240.0)) * 2 + 120.0,
        cancel_latency_s=lambda _: 3.0,
        memory_limit_bytes=8 * GiB,
    ),
    "test.steps": JobKind(StepsParams, lambda _: False, test_only=True),
    "test.crash": JobKind(CrashParams, lambda _: False, test_only=True),
    "test.hang": JobKind(EmptyParams, lambda _: False, test_only=True),
    "test.alloc": JobKind(AllocParams, lambda _: False, est_ram_bytes=_alloc_ram, test_only=True),
    "test.network": JobKind(EmptyParams, lambda _: False, test_only=True),
}
