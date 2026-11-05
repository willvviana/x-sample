"""Turning staged stems into durable project sources (ADR-0020).

Pure file and manifest-object work; `ProjectService.apply_separation` decides when it runs and
holds the project lock around the parts that change the project. Order matters:

1. verify every staged file (hashes, geometry, peaks) without touching the project;
2. rename files into `sources/` and `analysis/peaks/` (same volume: no copy, no extra disk);
3. one manifest edit adds all stems of the run;
4. remove the staging folder.

A crash after 2 and before 3 leaves content-addressed files nothing refers to; a repeat
promotion finds them, verifies them again and adopts them. The files are never deleted by an
edit, so a stem removed from the manifest can come back.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf

from xsample import __version__
from xsample.audio.peaks import Pyramid
from xsample.project import layout
from xsample.project.model import Derivation, Media, ProcessingRecord, Source
from xsample.project.store import ProjectError, now_iso
from xsample.separation.job import MANIFEST_NAME, STAGING, staging_dir

HASH_CHUNK = 1 << 20
PEAKS_NAME = "{sha16}.npz"


class PromotionError(ProjectError):
    """Staged stems cannot be promoted; nothing was added to the project."""


@dataclass
class PromotionReport:
    run_id: str
    added: list[str] = field(default_factory=list)  # new sources
    existing: list[str] = field(default_factory=list)  # already in the project, intact
    repaired: list[str] = field(default_factory=list)  # file restored for an existing source
    adopted: list[str] = field(default_factory=list)  # files left by an interrupted promotion
    discarded: bool = False  # the project was closed or changed; the staged stems were removed


@dataclass
class StagedStem:
    entry: dict[str, Any]
    staged: Path | None  # None when the file already sits in sources/ (interrupted promotion)
    dest: Path
    staged_peaks: Path | None
    dest_peaks: Path

    @property
    def source_id(self) -> str:
        return "src_" + str(self.entry["provenance_key"])[:12]


def dest_paths(root: Path, entry: dict[str, Any]) -> tuple[Path, Path]:
    sha = str(entry["sha256"])
    return (
        layout.resolve_inside(root, f"{layout.SOURCES}/{sha}.wav"),
        layout.resolve_inside(root, f"{layout.PEAKS}/{PEAKS_NAME.format(sha16=sha[:16])}"),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _pcm_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with sf.SoundFile(path) as f:
        for block in f.blocks(blocksize=1 << 18, dtype="float32", always_2d=True):
            digest.update(block.tobytes())
    return digest.hexdigest()


def _check_wav(path: Path, entry: dict[str, Any], project_rate: int) -> None:
    """Everything the worker reported must hold for the file on disk now."""
    try:
        if path.stat().st_size != entry["bytes"]:
            raise PromotionError(f"Stem {entry['stem']}: file size differs from the job result")
        if _sha256(path) != entry["sha256"]:
            raise PromotionError(f"Stem {entry['stem']}: SHA-256 differs from the job result")
        info = sf.info(path)
        if (info.samplerate, info.channels, info.frames) != (
            entry["sample_rate"],
            entry["channels"],
            entry["frames"],
        ):
            raise PromotionError(
                f"Stem {entry['stem']}: audio geometry differs from the job result"
            )
        if _pcm_sha256(path) != entry["pcm_sha256"]:
            raise PromotionError(f"Stem {entry['stem']}: sample hash differs from the job result")
    except (OSError, RuntimeError) as exc:
        raise PromotionError(f"Stem {entry['stem']}: file is unreadable ({exc})") from exc
    if entry["sample_rate"] != project_rate:
        raise PromotionError(
            f"Stem {entry['stem']} is {entry['sample_rate']} Hz; the project is {project_rate} Hz"
        )


def _check_peaks(path: Path, entry: dict[str, Any]) -> None:
    try:
        if _sha256(path) != entry["peaks_sha256"]:
            raise PromotionError(f"Stem {entry['stem']}: waveform data differs from the job result")
        pyr = Pyramid.load(path)
    except (OSError, ValueError, KeyError) as exc:
        raise PromotionError(f"Stem {entry['stem']}: waveform data is unreadable") from exc
    if pyr.frames != entry["frames"]:
        raise PromotionError(f"Stem {entry['stem']}: waveform data has the wrong length")


def staged_entry_paths(root: Path, run_id: str, entry: dict[str, Any]) -> tuple[Path, Path]:
    """The only staged locations an entry may name; anything else is refused."""
    folder = staging_dir(root, run_id)
    stem = str(entry["stem"])
    if entry["path"] != f"{STAGING}/{run_id}/{stem}.wav" or entry["peaks_path"] != (
        f"{STAGING}/{run_id}/{stem}.npz"
    ):
        raise PromotionError(f"Stem {stem}: unexpected staged file location")
    return folder / f"{stem}.wav", folder / f"{stem}.npz"


def verify_staged(root: Path, result: dict[str, Any], project_rate: int) -> list[StagedStem]:
    """Check every stem of a run. Reads the staged (or already placed) files; changes nothing."""
    run_id = str(result["run_id"])
    out: list[StagedStem] = []
    for entry in result["stems"]:
        staged, staged_peaks = staged_entry_paths(root, run_id, entry)
        dest, dest_peaks = dest_paths(root, entry)
        if staged.is_file():
            _check_wav(staged, entry, project_rate)
            use_staged: Path | None = staged
        elif dest.is_file():
            _check_wav(dest, entry, project_rate)  # left by an interrupted promotion
            use_staged = None
        else:
            raise PromotionError(f"Stem {entry['stem']}: the staged file is gone")
        peaks_src: Path | None = None
        if staged_peaks.is_file():
            _check_peaks(staged_peaks, entry)
            peaks_src = staged_peaks
        elif not dest_peaks.is_file():
            peaks_src = None  # rebuilt below from the verified stem
        out.append(StagedStem(entry, use_staged, dest, peaks_src, dest_peaks))
    return out


def _rebuild_peaks(stem_file: Path, rate: int, out: Path) -> None:
    from xsample.audio.peaks import PeakBuilder

    with sf.SoundFile(stem_file) as f:
        builder = PeakBuilder(rate, f.channels)
        for block in f.blocks(blocksize=1 << 18, dtype="float32", always_2d=True):
            builder.add(block)
    builder.finalize().save(out)


def _read_only(path: Path) -> None:
    path.chmod(stat.S_IREAD)


def _writable(path: Path) -> None:
    path.chmod(stat.S_IWRITE | stat.S_IREAD)


def place_files(
    stems: list[StagedStem],
    *,
    damaged: set[str],
    in_project: set[str],
    rate: int,
) -> tuple[list[str], list[str], list[str]]:
    """Move verified files into the project. Returns (placed, adopted, repaired) source ids.

    A destination that already holds the identical content-addressed file is adopted, a damaged
    one is replaced, and an intact one for a stem already in the project is left alone while
    the staged copy is dropped.
    """
    placed: list[str] = []
    adopted: list[str] = []
    repaired: list[str] = []
    for s in stems:
        sid = s.source_id
        if s.staged is None:
            adopted.append(sid)  # interrupted promotion: the file is already in place
        elif s.dest.exists() and sid in in_project and sid not in damaged:
            s.staged.unlink()  # idempotent repeat: keep the project's file
        else:
            s.dest.parent.mkdir(parents=True, exist_ok=True)
            if s.dest.exists():
                (repaired if sid in damaged else adopted).append(sid)
                _writable(s.dest)
            else:
                placed.append(sid)
            try:
                os.replace(s.staged, s.dest)
            except OSError as exc:
                raise PromotionError(
                    f"Could not move stem {s.entry['stem']} into place: {exc}"
                ) from exc
        _read_only(s.dest)
        if s.staged_peaks is not None:
            s.dest_peaks.parent.mkdir(parents=True, exist_ok=True)
            os.replace(s.staged_peaks, s.dest_peaks)
        elif not s.dest_peaks.is_file():
            _rebuild_peaks(s.dest, rate, s.dest_peaks)
    return placed, adopted, repaired


def make_sources(
    stems: list[StagedStem],
    result: dict[str, Any],
    params: dict[str, Any],
    parent_name: str,
    rate: int,
) -> list[Source]:
    now = now_iso()
    out: list[Source] = []
    for s in stems:
        e = s.entry
        prov = e["provenance"]
        stored = f"{layout.SOURCES}/{e['sha256']}.wav"
        source_id = s.source_id
        derived = Derivation(
            parent_source_id=params["source_id"],
            parent_pcm_sha256=params["media_sha256"],
            stem=e["stem"],
            provenance_key=e["provenance_key"],
            pcm_sha256=e["pcm_sha256"],
            model_id=prov["model_id"],
            model_version=prov["model_version"],
            model_identity=prov["model_identity"],
            backend=prov["backend"],
            segment_samples=prov["segment_samples"],
            overlap=prov["overlap"],
            resum_error_db=prov.get("resum_error_db"),
            test_double=bool(prov["test_double"]),
            license=prov["license"],
            created_at=now,
        )
        media = Media(
            path=stored,
            peaks_path=f"{layout.PEAKS}/{PEAKS_NAME.format(sha16=e['sha256'][:16])}",
            sample_rate=e["sample_rate"],
            channels=e["channels"],
            frames=e["frames"],
            pcm_sha256=e["pcm_sha256"],
            peak=float(e["peak"]),
            rms=float(e["rms"]),
            processing=[
                ProcessingRecord(
                    id=uuid.uuid4().hex[:12],
                    operation="separation.stem",
                    engine_version=__version__,
                    created_at=now,
                    params={
                        "model": prov["model_id"],
                        "model_identity": prov["model_identity"],
                        "stem": e["stem"],
                        "overlap": prov["overlap"],
                        "segment_samples": prov["segment_samples"],
                    },
                    inputs=[params["source_id"]],
                    output={"frames": e["frames"], "pcm_sha256": e["pcm_sha256"]},
                )
            ],
        )
        out.append(
            Source(
                id=source_id,
                sha256=e["sha256"],
                original_name=f"{parent_name} - {e['stem']}",
                stored_path=stored,
                size_bytes=e["bytes"],
                format_name="wav",
                codec="pcm_f32le",
                duration_s=e["duration_s"],
                sample_rate=e["sample_rate"],
                channels=e["channels"],
                bit_depth=32,
                bit_rate=e["sample_rate"] * e["channels"] * 32,
                origin="separation",
                imported_at=now,
                media=media,
                derived=derived,
            )
        )
    return out


def load_staged_result(root: Path, run_id: str) -> dict[str, Any] | None:
    """The job result a finished run left in its staging folder, if it is readable."""
    path = staging_dir(root, run_id) / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("run_id") == run_id else None


__all__ = [
    "PromotionError",
    "PromotionReport",
    "StagedStem",
    "dest_paths",
    "load_staged_result",
    "make_sources",
    "place_files",
    "verify_staged",
]
