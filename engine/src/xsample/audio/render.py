"""Mix a render plan to float32 stereo blocks; encode previews and export files.

A plan is a flat list of segments (one per audible clip) resolved by the API from the
project manifest, so workers never read or write the manifest. Only unity time maps are
supported (no stretching), so a segment maps source frames 1:1 onto the timeline.

Segments that name a bus (a track) are summed into it; the bus is then panned and, when its
effect chain is not neutral, processed by `audio/effects.py` (ADR-0027). Effects are computed
from the audio around each block, never from state carried between blocks, so a preview of a
region is the same audio as that region of the export.
"""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import soundfile as sf

from xsample.audio import effects
from xsample.audio.errors import AudioError, Cancelled
from xsample.audio.media import Metrics, processing_record

F32 = npt.NDArray[np.float32]
BLOCK_FRAMES = 65536
OUT_CHANNELS = 2

EXPORT_FORMATS: dict[str, tuple[str, str, set[str]]] = {
    "wav": ("WAV", ".wav", {"PCM_16", "PCM_24", "FLOAT"}),
    "flac": ("FLAC", ".flac", {"PCM_16", "PCM_24"}),
    # Encoded by FFmpeg (libmp3lame) from a 24-bit render; the subtype is the bit rate.
    "mp3": ("MP3", ".mp3", {"MP3_192", "MP3_320"}),
}
# With effects a block is processed together with seconds of audio before it, so larger
# blocks waste less work. Memory stays bounded by the block, not by the duration.
EFFECT_BLOCK_FRAMES = 262144


@dataclass(frozen=True)
class Segment:
    media_path: str
    media_channels: int
    source_in: int
    timeline_start: int
    duration: int
    gain: float  # track gain x clip gain
    bus: str = ""  # the track it is summed into; "" goes straight to the mix
    fade_in: int = 0  # frames from the segment's start
    fade_out: int = 0  # frames up to the segment's end

    @property
    def timeline_end(self) -> int:
        return self.timeline_start + self.duration


@dataclass(frozen=True)
class Bus:
    pan: float = 0.0
    effects: dict[str, Any] | None = None  # `project.model.Effects` as a dictionary


@dataclass(frozen=True)
class RenderPlan:
    sample_rate: int
    segments: tuple[Segment, ...]
    buses: dict[str, Bus] | None = None
    master_gain: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "segments": [s.__dict__ for s in self.segments],
            "buses": {k: b.__dict__ for k, b in (self.buses or {}).items()},
            "master_gain": self.master_gain,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RenderPlan:
        return cls(
            int(data["sample_rate"]),
            tuple(Segment(**s) for s in data["segments"]),
            {k: Bus(**b) for k, b in data.get("buses", {}).items()},
            float(data.get("master_gain", 1.0)),
        )

    @property
    def length(self) -> int:
        return max((s.timeline_end for s in self.segments), default=0)

    @property
    def has_effects(self) -> bool:
        return any(not effects.is_neutral(b.effects) for b in (self.buses or {}).values())


def _fade(seg: Segment, a: int, b: int) -> F32 | None:
    """Gain curve of the segment's fades over timeline frames [a, b), or None without fades.

    Raised-cosine ramps computed from the position inside the clip, so they do not depend on
    how the render is cut into blocks. Fades longer than the clip are shortened in proportion."""
    fade_in, fade_out = seg.fade_in, seg.fade_out
    if fade_in <= 0 and fade_out <= 0:
        return None
    if fade_in + fade_out > seg.duration:
        scale = seg.duration / (fade_in + fade_out)
        fade_in, fade_out = int(fade_in * scale), int(fade_out * scale)
    pos = np.arange(a - seg.timeline_start, b - seg.timeline_start, dtype=np.float64)
    curve = np.ones(len(pos))
    if fade_in > 0:
        ramp = np.clip((pos + 0.5) / fade_in, 0.0, 1.0)
        curve *= 0.5 - 0.5 * np.cos(np.pi * ramp)
    if fade_out > 0:
        ramp = np.clip((seg.duration - pos - 0.5) / fade_out, 0.0, 1.0)
        curve *= 0.5 - 0.5 * np.cos(np.pi * ramp)
    return curve.astype(np.float32)[:, None]


class _Reader:
    """Sums segments over a timeline range; keeps the sound files open between blocks."""

    def __init__(self) -> None:
        self.handles: dict[str, sf.SoundFile] = {}

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()

    def read(self, segments: list[Segment], start: int, stop: int) -> F32:
        """(stop - start, 2) frames; `start` may be negative (silence before the timeline)."""
        out = np.zeros((stop - start, OUT_CHANNELS), dtype=np.float32)
        for seg in segments:
            a, b = max(start, seg.timeline_start), min(stop, seg.timeline_end)
            if a >= b:
                continue
            handle = self.handles.get(seg.media_path)
            if handle is None:
                handle = self.handles[seg.media_path] = sf.SoundFile(seg.media_path)
            handle.seek(seg.source_in + (a - seg.timeline_start))
            data = handle.read(b - a, dtype="float32", always_2d=True)
            if len(data) < b - a:  # media shorter than the manifest claims: pad silence
                data = np.pad(data, ((0, b - a - len(data)), (0, 0)))
            if data.shape[1] == 1:
                data = np.repeat(data, OUT_CHANNELS, axis=1)
            data = data[:, :OUT_CHANNELS] * np.float32(seg.gain)
            curve = _fade(seg, a, b)
            out[a - start : b - start] += data if curve is None else data * curve
        return out


def render_blocks(
    plan: RenderPlan,
    start: int,
    end: int,
    block_frames: int | None = None,
    cancelled: Callable[[], bool] | None = None,
    meter: LevelMeter | None = None,
) -> Iterator[F32]:
    """Yield float32 (n, 2) blocks covering [start, end) of the timeline."""
    if not 0 <= start <= end:
        raise ValueError("invalid render range")
    if block_frames is None:
        block_frames = EFFECT_BLOCK_FRAMES if plan.has_effects else BLOCK_FRAMES
    buses = plan.buses or {}
    groups: dict[str, list[Segment]] = {}
    for seg in plan.segments:
        groups.setdefault(seg.bus if seg.bus in buses else "", []).append(seg)
    rate = plan.sample_rate
    master = np.float32(plan.master_gain)
    reader = _Reader()
    try:
        pos = start
        while pos < end:
            if cancelled and cancelled():
                raise Cancelled()
            stop = min(end, pos + block_frames)
            out = np.zeros((stop - pos, OUT_CHANNELS), dtype=np.float32)
            for name, segments in groups.items():
                bus = buses.get(name, Bus())
                if effects.is_neutral(bus.effects):
                    part = reader.read(segments, pos, stop)
                else:
                    assert bus.effects is not None
                    # Nothing sounds before frame 0, so the context never reaches further back.
                    first = max(0, pos - effects.history_frames(bus.effects, rate))
                    last = stop + effects.lookahead_frames(bus.effects, rate)
                    wide = reader.read(segments, first, last)
                    part = effects.process(wide, rate, bus.effects, first)[
                        pos - first : stop - first
                    ]
                    if cancelled and cancelled():
                        raise Cancelled()
                if bus.pan:
                    left, right = effects.pan_gains(bus.pan)
                    part = part * np.array([left, right], dtype=np.float32)
                if meter is not None:
                    meter.add_bus(name, segments, part, pos, reader if not name else None)
                out += part
            final = out if plan.master_gain == 1.0 else out * master
            if meter is not None:
                meter.add_master(final, pos)
            yield final
            pos = stop
    finally:
        reader.close()


class LevelMeter:
    """Peak levels in short windows, per track and for the master, while a range is rendered.

    Tracks with pan or effects have a bus of their own and are metered after them. The others
    share the plain group: each of those tracks is read again by itself (no effects to apply,
    so this is a sum of its clips at their gains and fades). Values are dBFS, one decimal,
    -90 for silence; the master is per channel and after the master gain."""

    FLOOR = -90.0

    def __init__(self, start: int, end: int, hop: int) -> None:
        self.start, self.hop = start, max(1, hop)
        self.windows = max(1, -(-(end - start) // self.hop))
        self.tracks: dict[str, npt.NDArray[np.float32]] = {}
        self.master = np.zeros((self.windows, OUT_CHANNELS), dtype=np.float32)

    def _peaks(self, block: F32, pos: int) -> tuple[int, npt.NDArray[np.float32]]:
        offset = pos - self.start
        first = offset // self.hop
        if len(block) == 0:
            return first, np.zeros((0, OUT_CHANNELS), dtype=np.float32)
        cuts = [0, *range((first + 1) * self.hop - offset, len(block), self.hop)]
        return first, np.maximum.reduceat(np.abs(block), cuts, axis=0)

    def _merge(self, target: npt.NDArray[np.float32], first: int, peaks: Any) -> None:
        stop = min(self.windows, first + len(peaks))
        if stop > first:
            np.maximum(target[first:stop], peaks[: stop - first], out=target[first:stop])

    def add_bus(
        self, name: str, segments: list[Segment], part: F32, pos: int, reader: Any | None
    ) -> None:
        if name:
            self._track(name, part, pos)
            return
        assert reader is not None
        stop = pos + len(part)
        for track in sorted({s.bus for s in segments}):
            alone = reader.read([s for s in segments if s.bus == track], pos, stop)
            self._track(track, alone, pos)

    def _track(self, name: str, block: F32, pos: int) -> None:
        target = self.tracks.setdefault(
            name, np.zeros((self.windows, OUT_CHANNELS), dtype=np.float32)
        )
        first, peaks = self._peaks(block, pos)
        self._merge(target, first, peaks)

    def add_master(self, block: F32, pos: int) -> None:
        first, peaks = self._peaks(block, pos)
        self._merge(self.master, first, peaks)

    @classmethod
    def db(cls, values: Any) -> list[float]:
        with np.errstate(divide="ignore"):
            levels = 20 * np.log10(np.maximum(np.asarray(values, dtype=np.float64), 1e-9))
        return [round(max(cls.FLOOR, float(v)), 1) for v in levels]

    def result(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "windows": self.windows,
            "master": [self.db(self.master[:, c]) for c in range(OUT_CHANNELS)],
            "tracks": {k: self.db(v.max(axis=1)) for k, v in sorted(self.tracks.items())},
        }


class Preview(NamedTuple):
    """A rendered preview and what summing the audible tracks did to its level."""

    wav: bytes
    peak: float  # largest absolute float sample before clipping
    clipped_samples: int  # samples beyond full scale, counted as export counts them
    levels: dict[str, Any] | None = None  # LevelMeter.result() when asked for


def render_preview(plan: RenderPlan, start: int, end: int, meter_hop: int | None = None) -> Preview:
    """16-bit stereo WAV of a short region for in-browser playback.

    The 16-bit encoding clips at full scale, exactly like the 16-bit export; the count and the
    peak are reported so a caller can warn rather than let the user hear distortion unannounced."""
    meter = LevelMeter(start, end, meter_hop) if meter_hop else None
    blocks = list(render_blocks(plan, start, end, meter=meter))
    audio = np.concatenate(blocks) if blocks else np.zeros((0, OUT_CHANNELS), dtype=np.float32)
    magnitude = np.abs(audio)
    peak = float(np.max(magnitude)) if magnitude.size else 0.0
    clipped = int(np.count_nonzero(magnitude > 1.0))
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(audio, -1.0, 1.0), plan.sample_rate, format="WAV", subtype="PCM_16")
    return Preview(buffer.getvalue(), peak, clipped, meter.result() if meter else None)


def preview_wav(plan: RenderPlan, start: int, end: int) -> bytes:
    return render_preview(plan, start, end).wav


def _write_mix(
    plan: RenderPlan,
    start: int,
    end: int,
    path: Path,
    sf_format: str,
    subtype: str,
    progress: Callable[[float], None],
    cancelled: Callable[[], bool],
) -> tuple[float, int, str]:
    """Render [start, end) into a sound file; returns peak, clipped samples and the hash of
    the float mix (before any encoding)."""
    total, done, peak, clipped = end - start, 0, 0.0, 0
    pcm = hashlib.sha256()
    with sf.SoundFile(
        path,
        mode="w",
        samplerate=plan.sample_rate,
        channels=OUT_CHANNELS,
        format=sf_format,
        subtype=subtype,
    ) as out:
        for block in render_blocks(plan, start, end, cancelled=cancelled):
            peak = max(peak, float(np.max(np.abs(block))))
            clipped += int(np.count_nonzero(np.abs(block) > 1.0))
            out.write(block if subtype == "FLOAT" else np.clip(block, -1.0, 1.0))
            pcm.update(block.tobytes())
            done += len(block)
            progress(done / total)
    return peak, clipped, pcm.hexdigest()


def _transcode(src: Path, dst: Path, sf_format: str, subtype: str) -> None:
    """Copy a sound file into another container or sample format, in blocks."""
    with (
        sf.SoundFile(src) as reader,
        sf.SoundFile(
            dst,
            mode="w",
            samplerate=reader.samplerate,
            channels=reader.channels,
            format=sf_format,
            subtype=subtype,
        ) as writer,
    ):
        while True:
            block = reader.read(BLOCK_FRAMES, dtype="float32", always_2d=True)
            if not len(block):
                break
            writer.write(block if subtype == "FLOAT" else np.clip(block, -1.0, 1.0))


def export_audio(
    plan: RenderPlan,
    start: int,
    end: int,
    dest_dir: Path,
    filename_stem: str,
    fmt: str,
    subtype: str,
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
    describe: dict[str, Any],
    master_lufs: float | None = None,
) -> dict[str, Any]:
    """Write the mix of [start, end) as a new file in `dest_dir`.

    WAV and FLAC without mastering are written directly. MP3, and any format with
    `master_lufs`, go through a float render first; mastering is `mastering.master` (gain to
    the loudness target under a -1 dBTP ceiling, a limiter only when needed). The finished
    file's loudness is measured and reported either way."""
    from xsample.audio import mastering  # starts FFmpeg; only the export needs it

    metrics = Metrics()
    if fmt not in EXPORT_FORMATS:
        raise AudioError(f"unsupported export format {fmt!r}")
    sf_format, ext, subtypes = EXPORT_FORMATS[fmt]
    if subtype not in subtypes:
        raise AudioError(f"{fmt.upper()} export supports {', '.join(sorted(subtypes))}")
    if end <= start:
        raise AudioError("Nothing to export: the selection is empty")
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"{filename_stem}{ext}"
    n = 1
    while final.exists():  # never overwrite an earlier export
        n += 1
        final = dest_dir / f"{filename_stem}-{n}{ext}"
    token = uuid.uuid4().hex
    tmp = dest_dir / f".{token}.part"
    rendered = dest_dir / f".{token}.render.wav"
    mastered = dest_dir / f".{token}.master.wav"
    total = end - start
    direct = fmt != "mp3" and master_lufs is None
    share = 1.0 if direct else 0.6
    master_report: dict[str, Any] | None = None
    try:
        peak, clipped, pcm_hash = _write_mix(
            plan,
            start,
            end,
            tmp if direct else rendered,
            sf_format if direct else "WAV",
            subtype if direct else "FLOAT",
            lambda f: progress(f * share, "Rendering"),
            cancelled,
        )
        if not direct:
            current = rendered
            if master_lufs is not None:
                progress(0.6, "Mastering")
                master_report = mastering.master(rendered, mastered, target_lufs=master_lufs)
                current = mastered
            if cancelled():
                raise Cancelled()
            progress(0.85, "Encoding")
            if fmt == "mp3":
                mastering.encode_mp3(current, tmp, int(subtype.removeprefix("MP3_")))
            else:
                _transcode(current, tmp, sf_format, subtype)
        if cancelled():
            raise Cancelled()
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        rendered.unlink(missing_ok=True)
        mastered.unlink(missing_ok=True)
    progress(0.95, "Measuring loudness")
    try:
        loud: dict[str, float | None] | None = mastering.loudness(final)
    except AudioError:
        loud = None  # the file is written; only its measurement is missing
    output: dict[str, Any] = {
        "file": final.name,
        "frames": total,
        "pcm_sha256": pcm_hash,
        # Level of the mix before mastering and encoding. Integer formats clip at full
        # scale; FLOAT keeps the values, so `clipped_samples` then counts samples a player
        # would clip.
        "peak": peak,
        "clipped_samples": clipped,
        "loudness": loud,
    }
    if master_report is not None:
        output["mastering"] = {
            key: master_report[key]
            for key in ("target_lufs", "ceiling_dbtp", "gain_db", "peaks_pushed_into_limiter_db")
        }
    record = processing_record(
        "export.render",
        {
            "format": fmt,
            "subtype": subtype,
            "start": start,
            "end": end,
            "master_lufs": master_lufs,
            **describe,
        },
        [],
        output,
    )
    return {
        "filename": final.name,
        "frames": total,
        "sample_rate": plan.sample_rate,
        "channels": OUT_CHANNELS,
        "format": fmt,
        "subtype": subtype,
        "size_bytes": final.stat().st_size,
        "peak": peak,
        "clipped_samples": clipped,
        "loudness": loud,
        "processing": record,
        "metrics": metrics.snapshot(),
    }
