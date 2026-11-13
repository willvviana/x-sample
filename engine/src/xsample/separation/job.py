"""Runs one separation inside a worker: project media in, temporary stem files out.

Nothing here knows which model runs. The media working copy is only read; stems go to a
staging folder `cache/tmp/separation/<run_id>/` that this module creates and removes. Staging
is not project state: a later step (S2) copies stems into the project through the edit
operations and then removes the folder. Until then the folder is disposable, so cancellation,
failure and stale leftovers all clean it up.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import numpy as np
import soundfile as sf

from xsample.audio.errors import AudioError
from xsample.audio.peaks import PeakBuilder
from xsample.project import layout
from xsample.separation.builtin import TEST_DOUBLE_NOTE, default_registry
from xsample.separation.disk import require_free
from xsample.separation.engine import Audio, Cancelled, SeparatorInfo, plan, separate_stream
from xsample.separation.provenance import make_provenance
from xsample.separation.registry import (
    BackendUnsupported,
    LicenseBlocked,
    SeparatorRegistry,
    UnknownModel,
)
from xsample.separation.rights import Purpose
from xsample.separation.stems import validate_stem_name
from xsample.separation.wavio import FloatWavWriter

STAGING = f"{layout.TMP}/separation"
RUN_ID = re.compile(r"^[0-9a-f]{32}$")
STALE_AFTER_S = 24 * 3600.0
HASH_CHUNK = 1 << 20
MANIFEST_NAME = "separation.json"
# A running worker keeps this file open. Windows will not delete an open file (Python opens
# without FILE_SHARE_DELETE), so the sweep can tell a live run from an abandoned one however
# long the run takes, without trusting folder ages alone.
ACTIVE_MARKER = ".active"


def staging_root(project: Path) -> Path:
    return layout.resolve_inside(project, STAGING)


def staging_dir(project: Path, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be 32 lowercase hex characters")
    return staging_root(project) / run_id


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _remove_tree(path: Path) -> None:
    # Only real directories directly inside the staging root are removed (never a link).
    if _is_link(path) or not path.is_dir():
        return
    shutil.rmtree(path, ignore_errors=True)


def cleanup(project: Path, run_id: str) -> None:
    """Remove one run's staging folder. Safe to call twice and for runs that never started."""
    _remove_tree(staging_dir(project, run_id))


def sweep_stale(project: Path, *, keep: set[str], older_than_s: float = STALE_AFTER_S) -> int:
    """Remove staging folders left by crashed or abandoned runs. Returns how many."""
    root = staging_root(project)
    if not root.is_dir():
        return 0
    removed = 0
    cutoff = time.time() - older_than_s
    for child in root.iterdir():
        if child.name in keep or not RUN_ID.fullmatch(child.name) or _is_link(child):
            continue
        try:
            if not child.is_dir() or child.stat().st_mtime >= cutoff:
                continue
            marker = child / ACTIVE_MARKER
            if marker.exists():
                marker.unlink()  # refused while a live worker holds it open
            _remove_tree(child)
            removed += 1
        except OSError:
            continue  # held by a running job (or unreadable): leave it alone
    return removed


class SoundFileSource:
    """Random-access reads of a project media working copy, mapped to the model's channels.

    The file is opened read-only and read segment by segment, so memory does not depend on
    the length. Positions past the end read as zeros.
    """

    def __init__(self, path: Path, *, channels: int) -> None:
        try:
            self._file = sf.SoundFile(path, mode="r")
        except (RuntimeError, OSError) as exc:
            raise AudioError(f"Not a readable audio file: {exc}") from exc
        self.sample_rate = int(self._file.samplerate)
        self.native_channels = int(self._file.channels)
        self.length = int(self._file.frames)
        self._channels = channels
        if self.native_channels != channels and {self.native_channels, channels} != {1, 2}:
            self.close()
            raise AudioError(
                f"The audio has {self.native_channels} channels and the model needs {channels}"
            )

    def read(self, start: int, count: int) -> Audio:
        out = np.zeros((self._channels, count), dtype=np.float32)
        end = min(start + count, self.length)
        if end <= start:
            return out
        self._file.seek(start)
        block = self._file.read(end - start, dtype="float32", always_2d=True)
        if block.shape[0] != end - start:
            raise AudioError("The audio file ended earlier than expected; it may be corrupt")
        if self.native_channels == self._channels:
            out[:, : end - start] = block.T
        elif self.native_channels == 1:
            out[:, : end - start] = block[:, 0]
        else:
            out[:, : end - start] = block.mean(axis=1)
        return out

    def close(self) -> None:
        self._file.close()


class WavStemSink:
    """Writes each stem as a deterministic float32 WAV plus its waveform peaks.

    Peaks and level statistics are built while the samples stream past, so promotion into a
    project needs no further audio pass in the API process.
    """

    def __init__(self, directory: Path, stems: tuple[str, ...], rate: int, channels: int) -> None:
        self.paths = {s: directory / f"{validate_stem_name(s)}.wav" for s in stems}
        self.peak_paths = {s: directory / f"{s}.npz" for s in stems}
        self.frames = dict.fromkeys(stems, 0)
        self.pcm = {s: hashlib.sha256() for s in stems}  # covers the samples only
        self.peak = dict.fromkeys(stems, 0.0)
        self._sumsq = dict.fromkeys(stems, 0.0)
        self._channels = channels
        self._builders = {s: PeakBuilder(rate, channels) for s in stems}
        self._writers: dict[str, FloatWavWriter] = {}
        for s, path in self.paths.items():
            self._writers[s] = FloatWavWriter(path, rate, channels)

    def write(self, stem: str, samples: Audio) -> None:
        block = np.ascontiguousarray(samples.T, dtype="<f4")
        self.pcm[stem].update(block.tobytes())
        self._writers[stem].write(block)
        self._builders[stem].add(block)
        self.peak[stem] = max(self.peak[stem], float(np.max(np.abs(block))) if block.size else 0.0)
        self._sumsq[stem] += float(np.sum(block.astype(np.float64) ** 2))
        self.frames[stem] += int(samples.shape[1])

    def rms(self, stem: str) -> float:
        n = max(1, self.frames[stem] * self._channels)
        return float(np.sqrt(self._sumsq[stem] / n))

    def finish(self) -> None:
        """Close the files and write the peak pyramids."""
        self.close()
        for stem, builder in self._builders.items():
            builder.finalize().save(self.peak_paths[stem])

    def close(self) -> None:
        for w in self._writers.values():
            w.close()


def _sha256(path: Path, cancelled: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            if cancelled():
                raise Cancelled
            digest.update(chunk)
    return digest.hexdigest()


def estimate_ram_bytes(info: SeparatorInfo) -> int:
    """Worker RAM for one run: the model, plus the streaming buffers (all O(segment))."""
    seg = info.segment_samples * info.channels
    # float64 accumulators per stem, the float32 stem/segment arrays and the overlap-add temps
    buffers = seg * (len(info.stems) * 8 * 2 + 8 * 4 + 4 * 4 * len(info.stems))
    return 256 * 1024**2 + info.ram_bytes + buffers


def estimate_stem_bytes(info: SeparatorInfo, frames: int) -> int:
    """Disk the staged stems need: float32 samples for every stem, plus peaks and headers."""
    return int(frames * info.channels * 4 * len(info.stems) * 1.08) + 1024 * len(info.stems)


def run_separation(
    *,
    project_dir: str,
    run_id: str,
    source_id: str,
    media_path: str,
    media_sha256: str,
    sample_rate: int,
    frames: int,
    model_id: str,
    purpose: Purpose,
    backend: str,
    overlap: float | None,
    allow_test_double: bool,
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
    registry: SeparatorRegistry | None = None,
) -> dict[str, Any]:
    project = Path(project_dir)
    registry = registry or default_registry()
    started = time.monotonic()

    media = layout.resolve_inside(project, media_path)
    if layout.resolve_inside(project, layout.MEDIA) not in media.parents:
        raise AudioError("Separation reads the project's working copy under cache/media")
    if not media.is_file():
        raise AudioError("The working copy of this audio is missing; rebuild it first")

    try:
        info = registry.info(model_id)
    except UnknownModel as exc:
        raise AudioError(f"Unknown separation model {model_id!r}") from exc
    if info.test_double and not allow_test_double:
        raise AudioError(f"{model_id} is a test double and cannot be used for real work")
    try:
        separator = registry.open(model_id, purpose, backend)
    except LicenseBlocked as exc:
        raise AudioError(str(exc)) from exc
    except BackendUnsupported as exc:
        raise AudioError(str(exc)) from exc
    info = separator.info

    source = SoundFileSource(media, channels=info.channels)
    try:
        if source.sample_rate != sample_rate:
            raise AudioError("The audio sample rate differs from the one the job was given")
        if source.sample_rate != info.sample_rate:
            raise AudioError(
                f"The audio is {source.sample_rate} Hz and {model_id} needs {info.sample_rate} "
                "Hz; resampling is not part of this step"
            )
        if source.length != frames:
            raise AudioError("The audio length differs from the one the job was given")
        if source.length == 0:
            raise AudioError("The audio is empty")

        require_free(project, estimate_stem_bytes(info, source.length), "the separated stems")
        sweep_stale(project, keep={run_id})
        out_dir = staging_dir(project, run_id)
        if out_dir.exists():
            raise AudioError("This separation run already exists")
        out_dir.mkdir(parents=True)
        sink: WavStemSink | None = None
        active: IO[bytes] | None = None
        try:
            active = (out_dir / ACTIVE_MARKER).open("wb")
            sink = WavStemSink(out_dir, info.stems, info.sample_rate, info.channels)
            _hop, segments = plan(
                source.length,
                info.segment_samples,
                info.default_overlap if overlap is None else overlap,
            )
            last = [0.0]

            def on_progress(fraction: float) -> None:
                now = time.monotonic()
                if fraction >= 1.0 or now - last[0] >= 0.1:
                    last[0] = now
                    progress(
                        0.97 * fraction, f"Separating ({round(fraction * segments)}/{segments})"
                    )

            progress(0.0, "Separating")
            report = separate_stream(
                separator, source, sink, overlap=overlap, progress=on_progress, cancelled=cancelled
            )
            sink.finish()
            if cancelled():
                raise Cancelled

            stems: list[dict[str, Any]] = []
            for stem in info.stems:
                path = sink.paths[stem]
                if sink.frames[stem] != source.length:
                    raise AudioError(
                        f"Stem {stem} has {sink.frames[stem]} samples, expected {source.length}"
                    )
                prov = make_provenance(
                    stem,
                    info=info,
                    report=report,
                    parent_source_id=source_id,
                    parent_pcm_sha256=media_sha256,
                )
                stems.append(
                    {
                        "stem": stem,
                        "path": f"{STAGING}/{run_id}/{path.name}",
                        "sample_rate": info.sample_rate,
                        "channels": info.channels,
                        "frames": sink.frames[stem],
                        "duration_s": sink.frames[stem] / info.sample_rate,
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path, cancelled),
                        "pcm_sha256": sink.pcm[stem].hexdigest(),
                        "peak": sink.peak[stem],
                        "rms": sink.rms(stem),
                        "peaks_path": f"{STAGING}/{run_id}/{sink.peak_paths[stem].name}",
                        "peaks_sha256": _sha256(sink.peak_paths[stem], cancelled),
                        "provenance": prov.to_json(),
                        "provenance_key": prov.cache_key(),
                    }
                )
            progress(0.99, "Finishing")
            result: dict[str, Any] = {
                "run_id": run_id,
                "source_id": source_id,
                "staging_dir": f"{STAGING}/{run_id}",
                "model": {
                    "id": info.id,
                    "version": info.version,
                    "identity": info.identity,
                    # Read after the run: a model may fall back to CPU when a GPU backend does
                    # not verify, and its report says why.
                    "backend": separator.info.backend,
                    "backend_report": getattr(separator, "backend_report", None),
                    "license_clearance": info.license.clearance,
                },
                # Staged output is disposable: the caller must copy or promote it into the
                # project before this time, after which a later run may sweep it.
                "temporary": True,
                "expires_after_s": STALE_AFTER_S,
                "test_double": info.test_double,
                "genuine_separation": not info.test_double,
                "notice": TEST_DOUBLE_NOTE if info.test_double else None,
                "stems": stems,
                "report": {
                    "samples": report.samples,
                    "segments": report.segments,
                    "segment_samples": report.segment_samples,
                    "hop_samples": report.hop_samples,
                    "overlap": report.overlap,
                    "resum_error_db": report.resum_error_db,
                },
                "metrics": {"elapsed_s": time.monotonic() - started},
            }
            (out_dir / MANIFEST_NAME).write_text(json.dumps(result), encoding="utf-8")
            progress(1.0, "Done")
            active.close()
            (out_dir / ACTIVE_MARKER).unlink(missing_ok=True)
            return result
        except BaseException:
            if sink is not None:
                sink.close()
            if active is not None:
                active.close()  # an open marker would stop the folder from being removed
            _remove_tree(out_dir)
            raise
    finally:
        source.close()
