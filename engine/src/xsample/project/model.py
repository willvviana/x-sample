"""Project manifest models (ADR-0006).

All positions are integer sample counts at `Project.sample_rate`. Original audio lives in
`sources/` and is never modified; clips reference a source range through a source-to-
timeline time map (piecewise-linear anchors). Phase 1 only creates unity (1:1) maps.
"""

from __future__ import annotations

import itertools
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 2: adds `analysis` (user corrections to detected analysis, ADR-0011). Format-1 manifests load
# unchanged (no corrections); they are written back as the current format.
# 3: tag corrections may be kind "vocal" and may reject a detected tag (present=false).
# 4: `Source.derived` and origin "separation" (a stem separated from another source, ADR-0020).
# Format 1-3 manifests load unchanged (no derivation) and are written back as 4.
# 5: `Clip.link_id` (clips edited together, ADR-0023). Additive: format 1-4 manifests load
# unchanged (no links, nothing is linked by the upgrade) and are written back as 5.
# 6: origin "generated" with `Source.generation` (what made an accepted take, ADR-0025) and
# `Project.lyrics`. Additive: format 1-5 manifests load unchanged and are written back as 6.
# 7: mixing (ADR-0027): `Track.pan`, `Track.effects`, `Clip.gain`, `Clip.fade_in`,
# `Clip.fade_out`, `Project.master`. Additive with neutral defaults: format 1-6 manifests
# load unchanged, sound the same, and are written back as 7.
# 8: crossfades: two clips on a track may overlap when the overlap is covered by the left
# clip's fade-out and the right clip's fade-in (`crossfaded`). Format 1-7 manifests load
# unchanged; an older engine refuses a format 8 manifest instead of rejecting the overlap.
FORMAT_VERSION = 8
MAX_LYRICS = 20000
MAX_CHORD_CORRECTIONS = 4000
MAX_TAGS = 100
MAX_TRACKS = 64


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProcessingRecord(_M):
    """Versioned provenance of a derived artefact (decode, export, ...)."""

    id: str
    operation: str
    engine_version: str
    created_at: str
    tool: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: list[str] = Field(default_factory=list)
    output: dict[str, Any] = Field(default_factory=dict)


class Media(_M):
    """Re-creatable decoded working copy of a source at the project rate."""

    path: str
    peaks_path: str
    sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1, le=2)
    frames: int = Field(gt=0)
    pcm_sha256: str
    peak: float
    rms: float
    processing: list[ProcessingRecord] = Field(default_factory=list)


class Source(_M):
    id: str = Field(pattern=r"^src_[0-9a-f]{12}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    original_name: str
    stored_path: str
    size_bytes: int = Field(gt=0)
    format_name: str
    codec: str
    duration_s: float | None = None
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    bit_depth: int | None = None
    bit_rate: int | None = None
    origin: Literal["import", "recording", "separation", "generated"] = "import"
    device: str | None = None
    imported_at: str
    media: Media | None = None
    derived: Derivation | None = None
    # For origin "generated": the take's own description (model, request, measurements).
    generation: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _origin_matches_derivation(self) -> Source:
        if (self.origin == "separation") != (self.derived is not None):
            raise ValueError("origin 'separation' and a derivation go together")
        if self.generation is not None and self.origin != "generated":
            raise ValueError("only a generated source describes a generation")
        return self


class Derivation(_M):
    """Where a derived source (a separated stem) came from, and under which rights.

    The license evidence is a snapshot taken when the stem was made: it travels with the audio
    so a later publishing check does not depend on the model still being installed.
    """

    kind: Literal["separation"] = "separation"
    schema_version: int = 1
    parent_source_id: str = Field(pattern=r"^src_[0-9a-f]{12}$")
    parent_pcm_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    stem: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    provenance_key: str = Field(pattern=r"^[0-9a-f]{32}$")
    pcm_sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="samples of this stem only")
    model_id: str
    model_version: str
    model_identity: str
    backend: str
    segment_samples: int = Field(gt=0)
    overlap: float = Field(ge=0.0, le=0.75)
    resum_error_db: float | None = None
    test_double: bool = False
    license: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class Anchor(_M):
    source: int = Field(ge=0)
    timeline: int = Field(ge=0)


class Equaliser(_M):
    low_db: float = Field(default=0.0, ge=-18.0, le=18.0)  # shelf below about 250 Hz
    mid_db: float = Field(default=0.0, ge=-18.0, le=18.0)  # wide bell around 1 kHz
    high_db: float = Field(default=0.0, ge=-18.0, le=18.0)  # shelf above about 4 kHz


class Compressor(_M):
    enabled: bool = False
    threshold_db: float = Field(default=-18.0, ge=-60.0, le=0.0)
    ratio: float = Field(default=3.0, ge=1.0, le=20.0)
    makeup_db: float = Field(default=0.0, ge=0.0, le=24.0)


class Delay(_M):
    mix: float = Field(default=0.0, ge=0.0, le=1.0)  # level of the echoes; 0 is off
    time_ms: float = Field(default=350.0, ge=20.0, le=2000.0)
    feedback: float = Field(default=0.35, ge=0.0, le=0.85)


class Reverb(_M):
    mix: float = Field(default=0.0, ge=0.0, le=1.0)  # level of the reverberation; 0 is off
    size: float = Field(default=0.5, ge=0.0, le=1.0)  # 0.6 s to 3 s decay


class Effects(_M):
    """A track's effect chain, in this order (`audio/effects.py`). The defaults change nothing."""

    eq: Equaliser = Field(default_factory=Equaliser)
    compressor: Compressor = Field(default_factory=Compressor)
    delay: Delay = Field(default_factory=Delay)
    reverb: Reverb = Field(default_factory=Reverb)


class Master(_M):
    gain: float = Field(default=1.0, ge=0.0, le=4.0)


class Track(_M):
    id: str
    name: str = Field(min_length=1, max_length=120)
    muted: bool = False
    solo: bool = False
    gain: float = Field(default=1.0, ge=0.0, le=4.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)  # -1 left, 0 centre, 1 right
    effects: Effects = Field(default_factory=Effects)


class Clip(_M):
    id: str
    track_id: str
    source_id: str
    source_in: int = Field(ge=0)
    timeline_start: int = Field(ge=0)
    duration: int = Field(gt=0)
    time_map: list[Anchor]
    # Clips sharing a link id are moved, trimmed and split together (ADR-0023). None: independent.
    link_id: str | None = Field(default=None, pattern=r"^lnk_[0-9a-f]{10}$")
    gain: float = Field(default=1.0, ge=0.0, le=4.0)
    # Fade lengths in samples, measured from the clip's own start and end.
    fade_in: int = Field(default=0, ge=0)
    fade_out: int = Field(default=0, ge=0)

    @property
    def timeline_end(self) -> int:
        return self.timeline_start + self.duration


class Sample(_M):
    """A named slice of a source (non-destructive); exported or placed on a track on demand."""

    id: str
    name: str = Field(min_length=1, max_length=120)
    source_id: str
    source_in: int = Field(ge=0)
    duration: int = Field(gt=0)
    created_at: str


class ExportRecord(_M):
    id: str
    filename: str
    kind: Literal["sample", "selection"]
    format: str
    subtype: str
    frames: int
    sample_rate: int
    channels: int
    size_bytes: int
    created_at: str
    processing: ProcessingRecord


class HistoryEntry(_M):
    id: str
    at: str
    operation: str
    params: dict[str, Any] = Field(default_factory=dict)


class BeatGridCorrection(_M):
    """Corrections to the detected beat grid, applied in this order: bpm or scale, offset,
    meter, downbeat shift."""

    bpm: float | None = Field(
        default=None, ge=20.0, le=300.0, description="replace the grid with a constant tempo"
    )
    scale: Literal["half", "normal", "double"] = "normal"
    half_phase: int = Field(default=0, ge=0, le=1, description="which beats 'half' keeps")
    offset: int = Field(default=0, ge=-192000, le=192000, description="shift in samples")
    meter: int | None = Field(default=None, ge=2, le=12)
    downbeat_shift: int = Field(default=0, ge=0, le=11, description="beats to move beat 1 by")

    def is_identity(self) -> bool:
        return self == BeatGridCorrection()


class KeyCorrection(_M):
    tonic: int = Field(ge=0, le=11)
    mode: Literal["major", "minor"]


class ChordCorrection(_M):
    """Replaces whatever was detected between start and end (source samples)."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    root: int | None = Field(default=None, ge=0, le=11, description="None = no chord")
    quality: Literal["maj", "min", "7", "maj7", "min7"] | None = None
    bass: int | None = Field(default=None, ge=0, le=11)

    @model_validator(mode="after")
    def _check(self) -> ChordCorrection:
        if self.end <= self.start:
            raise ValueError("chord end must be after its start")
        if (self.root is None) != (self.quality is None):
            raise ValueError("root and quality must both be set, or both be empty")
        return self


class TagCorrection(_M):
    """A user tag. present=False rejects a detected tag with the same kind and label."""

    kind: Literal["genre", "instrument", "vocal"]
    label: str = Field(min_length=1, max_length=60)
    present: bool = True


class AnalysisCorrections(_M):
    """User corrections for one source. Kept in the manifest, never in the analysis cache, so
    re-running the analysis does not lose them."""

    beat_grid: BeatGridCorrection = Field(default_factory=BeatGridCorrection)
    key: KeyCorrection | None = None
    chords: list[ChordCorrection] = Field(default_factory=list, max_length=MAX_CHORD_CORRECTIONS)
    tags: list[TagCorrection] = Field(default_factory=list, max_length=MAX_TAGS)
    updated_at: str | None = None


class Project(_M):
    format_version: int = FORMAT_VERSION
    id: str
    name: str = Field(min_length=1, max_length=120)
    created_at: str
    modified_at: str
    revision: int = 0
    engine_version: str
    sample_rate: int = Field(gt=0)
    tracks: list[Track] = Field(default_factory=list)
    clips: list[Clip] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    samples: list[Sample] = Field(default_factory=list)
    exports: list[ExportRecord] = Field(default_factory=list)
    history: list[HistoryEntry] = Field(default_factory=list)
    analysis: dict[str, AnalysisCorrections] = Field(default_factory=dict)
    lyrics: str = Field(default="", max_length=MAX_LYRICS)
    master: Master = Field(default_factory=Master)

    @model_validator(mode="after")
    def _check_integrity(self) -> Project:
        problems = integrity_problems(self)
        if problems:
            raise ValueError("; ".join(problems[:5]))
        return self

    def source(self, source_id: str) -> Source:
        for s in self.sources:
            if s.id == source_id:
                return s
        raise KeyError(source_id)


def crossfaded(left: Clip, right: Clip) -> bool:
    """Two clips on one track may overlap only as a crossfade (format 8): the right one starts
    inside the left one, ends after it, and the overlap is covered by the left clip's fade-out
    and the right clip's fade-in."""
    overlap = left.timeline_end - right.timeline_start
    return (
        left.timeline_start < right.timeline_start
        and right.timeline_end > left.timeline_end
        and 0 < overlap <= min(left.fade_out, right.fade_in)
    )


# --- time map -------------------------------------------------------------------------


def unity_time_map(source_in: int, timeline_start: int, duration: int) -> list[Anchor]:
    return [
        Anchor(source=source_in, timeline=timeline_start),
        Anchor(source=source_in + duration, timeline=timeline_start + duration),
    ]


def _map(anchors: list[Anchor], value: int, frm: str, to: str) -> int:
    """Integer piecewise-linear interpolation (floor), extrapolating on the end segments."""
    pts = [(getattr(a, frm), getattr(a, to)) for a in anchors]
    if len(pts) < 2:
        raise ValueError("a time map needs at least two anchors")
    seg = 0
    for i in range(len(pts) - 1):
        seg = i
        if value < pts[i + 1][0]:
            break
    (x0, y0), (x1, y1) = pts[seg], pts[seg + 1]
    return int(y0 + ((value - x0) * (y1 - y0)) // (x1 - x0))


def timeline_to_source(clip: Clip, position: int) -> int:
    return _map(clip.time_map, position, "timeline", "source")


def source_to_timeline(clip: Clip, position: int) -> int:
    return _map(clip.time_map, position, "source", "timeline")


def is_unity(clip: Clip) -> bool:
    return all(
        (b.source - a.source) == (b.timeline - a.timeline)
        for a, b in zip(clip.time_map, clip.time_map[1:], strict=False)
    )


# --- integrity --------------------------------------------------------------------------


def _derived_problems(s: Source, sources: dict[str, Source]) -> list[str]:
    """Rules for a separated stem. Its file is its own decoded audio: one copy, no cache."""
    d = s.derived
    assert d is not None
    problems: list[str] = []
    if d.parent_source_id not in sources:
        problems.append(f"source {s.id}: its parent {d.parent_source_id} is not in the project")
    else:
        seen = {s.id}
        cur = sources[d.parent_source_id]
        while cur.derived is not None:
            if cur.id in seen:
                problems.append(f"source {s.id}: derivation cycle")
                break
            seen.add(cur.id)
            nxt = sources.get(cur.derived.parent_source_id)
            if nxt is None:
                break
            cur = nxt
    if s.stored_path != f"sources/{s.sha256}.wav":
        problems.append(f"source {s.id}: a stem is stored as sources/<sha256>.wav")
    if s.media is None:
        problems.append(f"source {s.id}: a stem always has its audio")
    else:
        if s.media.path != s.stored_path:
            problems.append(f"source {s.id}: a stem's audio is its stored file")
        if s.media.pcm_sha256 != d.pcm_sha256:
            problems.append(f"source {s.id}: sample hash differs from its derivation")
    if s.id != "src_" + d.provenance_key[:12]:
        problems.append(f"source {s.id}: id does not match its provenance key")
    return problems


def integrity_problems(p: Project) -> list[str]:
    problems: list[str] = []

    def unique(kind: str, ids: list[str]) -> None:
        if len(ids) != len(set(ids)):
            problems.append(f"duplicate {kind} ids")

    unique("track", [t.id for t in p.tracks])
    unique("clip", [c.id for c in p.clips])
    unique("source", [s.id for s in p.sources])
    unique("sample", [s.id for s in p.samples])
    if len(p.tracks) > MAX_TRACKS:
        problems.append(f"more than {MAX_TRACKS} tracks")

    tracks = {t.id for t in p.tracks}
    sources = {s.id: s for s in p.sources}
    for s in p.sources:
        if s.media and s.media.sample_rate != p.sample_rate:
            problems.append(f"source {s.id}: media rate differs from the project rate")
        if s.derived is not None:
            problems.extend(_derived_problems(s, sources))

    def frames_of(source_id: str) -> int | None:
        src = sources.get(source_id)
        return src.media.frames if src and src.media else None

    for c in p.clips:
        if c.track_id not in tracks:
            problems.append(f"clip {c.id}: unknown track")
        if c.source_id not in sources:
            problems.append(f"clip {c.id}: unknown source")
            continue
        if len(c.time_map) < 2:
            problems.append(f"clip {c.id}: time map needs two anchors")
        else:
            a, b = c.time_map[0], c.time_map[-1]
            if a.source != c.source_in or a.timeline != c.timeline_start:
                problems.append(f"clip {c.id}: time map does not start at the clip start")
            if b.timeline != c.timeline_end:
                problems.append(f"clip {c.id}: time map does not end at the clip end")
            for x, y in zip(c.time_map, c.time_map[1:], strict=False):
                if y.source <= x.source or y.timeline <= x.timeline:
                    problems.append(f"clip {c.id}: time map must be strictly increasing")
                    break
            if not is_unity(c):
                problems.append(f"clip {c.id}: only unity time maps are supported")
        total = frames_of(c.source_id)
        if total is not None and c.source_in + c.duration > total:
            problems.append(f"clip {c.id}: extends past the end of its source")
    for source_id in p.analysis:
        if source_id not in sources:
            problems.append(f"analysis corrections for unknown source {source_id}")
    for smp in p.samples:
        smp_total = frames_of(smp.source_id)
        if smp.source_id not in sources:
            problems.append(f"sample {smp.id}: unknown source")
        elif smp_total is not None and smp.source_in + smp.duration > smp_total:
            problems.append(f"sample {smp.id}: extends past the end of its source")

    by_track: dict[str, list[Clip]] = {}
    for c in p.clips:
        by_track.setdefault(c.track_id, []).append(c)
    for track_id, clips in by_track.items():
        clips.sort(key=lambda clip: clip.timeline_start)
        for left, right in itertools.pairwise(clips):
            if right.timeline_start < left.timeline_end and not crossfaded(left, right):
                problems.append(f"track {track_id}: clips {left.id} and {right.id} overlap")
    return problems
