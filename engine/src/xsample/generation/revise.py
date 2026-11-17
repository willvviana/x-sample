"""Revising one instrument of a structured composition (ADR-0026 addendum).

A revision is a take like any other (`generated/<run_id>/`), made from the stored score of the
piece: the spec is rebuilt with the requested change (a new version of one part, a different
instrument in its place, or an added instrument), the composer writes the piece again, and only
the changed part is kept and rendered. The composer keeps every other part note for note the
same (`Spec.variations`, `Spec.roles`), and nothing else is re-rendered: the other tracks of the
project stay exactly as they are. When sections are chosen, the new part is used inside them and
the previous version everywhere else.

Accepting the take puts the new audio in place of the old part's clips (the old source stays in
the project and one undo brings it back), or on a new track for an added instrument.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio import mastering
from xsample.audio.errors import AudioError
from xsample.generation import compose_job, composer, midi, post, runtime
from xsample.generation.job import TAKE_AUDIO, TAKE_META, take_dir
from xsample.generation.proc import ChildCancelled
from xsample.project import layout

BLOCK = 1 << 16
ACTIONS = ("regenerate", "replace", "add")


def spec_of(score: dict[str, Any]) -> composer.Spec:
    """The spec a stored score was written from (older scores have no variations or roles)."""
    s = score["spec"]
    roles = score.get("roles") or {}
    return composer.Spec(
        title=str(s["title"]),
        style=str(s["style"]),
        bpm=float(s["bpm"]),
        tonic=int(s["tonic"]),
        mode=str(s["mode"]),
        duration_s=float(s["duration_s"]),
        instruments=tuple(s["instruments"]),
        seed=int(s["seed"]),
        variations=tuple((str(k), int(v)) for k, v in (s.get("variations") or {}).items()),
        roles=(roles.get("chords"), roles.get("theme"), roles.get("second")),
        form=str(s.get("form") or "auto"),
    )


def spec_dict(spec: composer.Spec) -> dict[str, Any]:
    return {
        "title": spec.title,
        "style": spec.style,
        "bpm": spec.bpm,
        "tonic": spec.tonic,
        "mode": spec.mode,
        "duration_s": spec.duration_s,
        "instruments": list(spec.instruments),
        "seed": spec.seed,
        "variations": dict(spec.variations),
        "form": spec.form,
    }


def revised_spec(
    spec: composer.Spec, action: str, slug: str, new_slug: str | None, variation: int
) -> tuple[composer.Spec, str]:
    """The spec with the change applied, and the slug of the part to keep."""
    if action not in ACTIONS:
        raise composer.CompositionError(f"Unknown change '{action}'")
    instruments = list(spec.instruments)
    roles = spec.roles or (None, None, None)
    variations = dict(spec.variations)
    if action == "add":
        if slug in instruments:
            raise composer.CompositionError(f"The piece already has a {slug} part")
        instruments.append(slug)
        variations[slug] = variation
        target = slug
    else:
        if slug not in instruments:
            raise composer.CompositionError(f"The piece has no {slug} part")
        if action == "regenerate":
            variations[slug] = variation
            target = slug
        else:
            if not new_slug or new_slug == slug:
                raise composer.CompositionError("Choose a different instrument")
            if new_slug in instruments:
                raise composer.CompositionError(f"The piece already has a {new_slug} part")
            instruments[instruments.index(slug)] = new_slug
            roles = tuple(new_slug if r == slug else r for r in roles)  # type: ignore[assignment]
            variations.pop(slug, None)
            variations[new_slug] = variation
            target = new_slug
    out = replace(
        spec,
        instruments=tuple(instruments),
        roles=roles,
        variations=tuple(sorted((k, v) for k, v in variations.items() if v)),
    )
    out.check()
    return out, target


def _notes(stored: list[list[Any]], channel: int) -> list[midi.Note]:
    return [midi.Note(float(a), float(b), int(c), int(d), channel) for a, b, c, d in stored]


def _controls(stored: list[list[Any]], channel: int) -> list[midi.Control]:
    return [midi.Control(float(a), int(b), int(c), channel) for a, b, c in stored]


def merge_sections(
    new: dict[str, Any], old: dict[str, Any] | None, ranges: list[tuple[float, float]]
) -> dict[str, Any]:
    """The new part inside `ranges` (by note start), the old part everywhere else."""
    if not ranges or old is None:
        return new
    channel = int(new["channel"])

    def inside(t: float) -> bool:
        return any(a <= t < b for a, b in ranges)

    notes = [n for n in new["notes"] if inside(n.start)]
    notes += [n for n in _notes(old["notes"], channel) if not inside(n.start)]
    controls = [c for c in new["controls"] if inside(c.time) or c.time <= 0.0]
    controls += [
        c for c in _controls(old["controls"], channel) if not inside(c.time) and c.time > 0
    ]
    return {
        **new,
        "notes": sorted(notes, key=lambda n: n.start),
        "controls": sorted(controls, key=lambda c: c.time),
    }


def _write_part(src: Path, dst: Path, gain_db: float, frames: int, rate: int) -> None:
    """Level one rendered part like `compose_job.write_stems` does, at the piece's length."""
    gain = np.float32(10 ** (gain_db / 20))
    fade = min(rate // 2, frames)
    with (
        sf.SoundFile(src) as reader,
        sf.SoundFile(dst, "w", samplerate=rate, channels=2, subtype="PCM_24", format="WAV") as out,
    ):
        for start in range(0, frames, BLOCK):
            n = min(BLOCK, frames - start)
            data = reader.read(n, dtype="float32", always_2d=True)
            if len(data) < n:
                data = np.vstack([data, np.zeros((n - len(data), data.shape[1]), np.float32)])
            tail = np.clip((frames - np.arange(start, start + n)) / fade, 0.0, 1.0)
            out.write(data * gain * tail.astype(np.float32)[:, None])


def _mix(files: list[Path], dst: Path, frames: int, rate: int) -> None:
    """Sum the current parts with the new one, for listening to the change in context."""
    with sf.SoundFile(dst, "w", samplerate=rate, channels=2, subtype="PCM_24") as out:
        for _start, blocks in compose_job._blocks(files, frames):
            total = np.zeros((len(blocks[0]), 2), np.float32)
            for block in blocks:
                total += block if block.shape[1] == 2 else np.repeat(block[:, :1], 2, axis=1)
            out.write(np.clip(total, -1.0, 1.0))


def run_revision(
    params: dict[str, Any],
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
) -> dict[str, Any]:
    started = time.monotonic()
    rev = params["revision"]
    project = Path(params["project_dir"])
    paths = runtime.Paths(Path(params["data_dir"]))
    rate = int(params["sample_rate"])
    folder = take_dir(project, params["run_id"])
    work = folder / "work"
    for sub in (work, folder / "stems", folder / "midi"):
        sub.mkdir(parents=True, exist_ok=True)

    def check() -> None:
        if cancelled():
            raise ChildCancelled

    base_path = layout.resolve_inside(project, rev["base_score"])
    base = json.loads(base_path.read_text("utf-8"))
    progress(0.03, "Writing the new part")
    spec, target = revised_spec(
        spec_of(base), rev["action"], rev["slug"], rev.get("new_slug"), int(rev["variation"])
    )
    score = composer.compose(spec)
    # A revision is played and rendered like the piece it changes (ADR-0032, ADR-0033).
    score["performance"] = base.get("performance") or "composer"
    score["renderers"] = dict(base.get("renderers") or {})
    if score["performance"] == "phrased":
        compose_job.apply_performance(score, sung=spec.form == "song")
    if abs(score["total_s"] - float(base["total_s"])) > 1e-6:
        raise AudioError("The revised piece does not have the same length as the original")
    part = next(p for p in score["parts"] if p["slug"] == target)
    old = next((p for p in base["parts"] if p["slug"] == rev["slug"]), None)
    sections = [s for i, s in enumerate(base["sections"]) if i in set(rev.get("sections") or [])]
    if sections and rev["action"] != "regenerate":
        raise composer.CompositionError("Only a new version of a part can be limited to sections")
    part = merge_sections(part, old, [(float(s["start_s"]), float(s["end_s"])) for s in sections])
    if not part["notes"]:
        raise composer.CompositionError(
            f"The {part['name'].lower()} would have nothing to play in this piece: "
            "another instrument already has its role"
        )
    check()
    runtime.verify_file(paths.soundfont, runtime.SOUNDFONT_PINNED, check)
    progress(0.15, f"Rendering {part['name'].lower()}")
    midi_path = folder / "midi" / f"{target}.mid"
    part["renderer"] = compose_job.pick_renderer(part, score, paths, check)
    rendered, gain = compose_job.render_part(
        part, score, paths, rate, midi_path, work, cancelled, part["renderer"]
    )
    check()
    frames = round(float(base["total_s"]) * rate)
    trim = float(rev.get("common_trim_db", 0.0))
    stem = folder / "stems" / f"{target}.wav"
    progress(0.75, "Levelling the part")
    _write_part(rendered, stem, gain + trim, frames, rate)
    check()
    progress(0.85, "Mixing it with the other parts")
    context = [layout.resolve_inside(project, c) for c in rev.get("context") or []]
    mix = folder / TAKE_AUDIO
    _mix([*context, stem], mix, frames, rate)
    measurements = post.measure(mix)
    stored_part = {
        **{k: v for k, v in part.items() if k not in ("notes", "controls")},
        "notes": [[round(n.start, 4), round(n.duration, 4), n.pitch, n.velocity]
                  for n in part["notes"]],
        "controls": [[round(c.time, 4), c.controller, c.value] for c in part["controls"]],
    }  # fmt: skip
    (folder / compose_job.SCORE).write_text(
        json.dumps({
            **{k: v for k, v in score.items() if k != "parts"},
            "spec": spec_dict(spec),
            "parts": [stored_part],
            "common_trim_db": trim,
            "revision_of": rev["base_score"],
        }),
        "utf-8",
    )  # fmt: skip
    names = [s["name"] for s in sections]
    label = {
        "regenerate": f"New version of the {part['name'].lower()}"
        + (f" in {', '.join(names)}" if names else ""),
        "replace": f"{old['name'] if old else rev['slug']} replaced by {part['name'].lower()}",
        "add": f"{part['name']} added",
    }[rev["action"]]
    wall = time.monotonic() - started
    meta: dict[str, Any] = {
        "id": params["run_id"],
        "task": "composition_revision",
        "engine": "composer",
        "title": f"{base['spec']['title']}: {label}"[:120],
        "prompt": params.get("prompt", ""),
        "lyrics": "",
        "instrument": target,
        "vocal_kind": None,
        "fidelity": 1.0,
        "fidelity_mapping": "not used: the other parts are kept as they are",
        "seed": spec.seed,
        "source_id": rev.get("replaces_source_id"),
        "reference_source_id": None,
        "device": "cpu",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": [
            label + ". Every other part is unchanged; only this part was rendered.",
            "take.wav is this part mixed with the parts as they are in the project, for "
            "listening; accepting adds only this part.",
        ],
        "model": {
            "name": compose_job.ENGINE_NAME,
            "kind": compose_job.ENGINE_KIND,
            "fluidsynth": runtime.FLUIDSYNTH_VERSION,
            "soundfont": runtime.SOUNDFONT,
            "license": f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
        },
        "composition": {
            "bpm": score["bpm"],
            "key": score["key"],
            "meter": score["meter"],
            "style": score["style"],
            "bars": score["bars"],
            "sections": score["sections"],
            "roles": score["roles"],
            "common_trim_db": trim,
        },
        "revision": {
            "action": rev["action"],
            "slug": rev["slug"],
            "new_slug": rev.get("new_slug"),
            "variation": int(rev["variation"]),
            "sections": names,
            "base_score": rev["base_score"],
            "composition_id": rev["composition_id"],
            "replaces_source_id": rev.get("replaces_source_id"),
            "place_at": int(rev.get("place_at", 0)),
        },
        "parts": [
            {
                "slug": target,
                "name": part["name"],
                "file": f"stems/{stem.name}",
                "midi": f"midi/{target}.mid",
                "notes": len(part["notes"]),
                "program": part["program"],
                "gain_db": round(gain + trim, 2),
                "target_lufs": part["target_lufs"],
                "highpass_hz": part["highpass_hz"],
                "pan": part["pan"],
                "reverb_send": part["reverb_send"],
                "measurements": post.measure(stem),
            }
        ],
        "measurements": measurements,
        "timings": {"wall_s": round(wall, 1), "audio_s": measurements["duration_s"]},
        "file": TAKE_AUDIO,
    }
    loud = mastering.loudness(stem)["integrated_lufs"]
    if loud is None:
        raise AudioError(f"The new {part['name'].lower()} part is silent")
    shutil.rmtree(work, ignore_errors=True)
    (folder / TAKE_META).write_text(json.dumps(meta, indent=1), "utf-8")
    progress(1.0, "Done")
    return {"run_id": params["run_id"], "take": meta}
