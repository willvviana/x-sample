"""The `compose_music` job: a structured composition rendered one instrument at a time.

The take is a folder under `generated/<run_id>/` like any other take (`take.wav` is the mix
of the parts, for listening), plus `stems/<instrument>.wav`, `midi/<instrument>.mid` and
`score.json` with every note, so each instrument is a genuine separate track and the piece
can be revised later without starting over. Audio is processed in blocks: memory does not
grow with the length of the piece.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio import mastering
from xsample.audio.errors import AudioError, Cancelled
from xsample.audio.ffmpeg import find_tool
from xsample.generation import composer, midi, post, runtime
from xsample.generation.job import TAKE_AUDIO, TAKE_META, cleanup, take_dir
from xsample.generation.proc import ChildCancelled, ChildFailed, run_child

ENGINE_NAME = "X-Sample Structured Composition + FluidSynth"
ENGINE_KIND = (
    "rule-based composition (notes written by X-Sample), each instrument rendered by itself "
    "with a SoundFont; not a neural model"
)
HEADROOM_DBFS = -3.0  # sample peak of the mix of all parts
TIMING_KEY = "composer:cpu"
SCORE = "score.json"
BLOCK = 1 << 16

Progress = Callable[[float, str], None]


def spec_from(params: dict[str, Any]) -> composer.Spec:
    return composer.Spec(
        title=str(params["title"]),
        style=str(params["style"]),
        bpm=float(params["bpm"]),
        tonic=int(params["tonic"]),
        mode=str(params["mode"]),
        duration_s=float(params["duration_s"]),
        instruments=tuple(params["instruments"]),
        seed=int(params["seed"]),
        form=str(params.get("form") or "auto"),
    )


def apply_performance(score: dict[str, Any], settings: Any = None, sung: bool = False) -> None:
    """Replace each part's playing with the performance layer's (ADR-0032). The written score
    (`part["score"]`) is kept; the composer's set-up controllers (volume, pan, reverb send)
    are kept, its timing, velocity and expression variation are not. Drums keep the composer's
    own playing (the layer has no drum rules)."""
    from xsample.generation import performance

    firsts = [int(s["first_bar"]) for s in score["sections"]]
    if settings is None:
        # Song form: the verse and the chorus are where the singer will be; the accompaniment
        # leaves the vocal register room there.
        spans = tuple(
            (float(s["start_s"]), float(s["end_s"]))
            for s in score["sections"]
            if sung and s["role"] in ("theme", "peak")
        )
        settings = performance.Settings(vocal_spans=spans)
    for part in score["parts"]:
        if part["slug"] == "drums" or not part.get("score"):
            continue
        setup = [c for c in part["controls"] if c.time <= 0.0 and c.controller in (7, 10, 91, 93)]
        end = [c for c in part["controls"] if c.controller == 7 and c.time > 0.0]
        notes, controls = performance.perform(part, score["bar_starts_s"], float(score["bpm"]),
                                              firsts, settings)  # fmt: skip
        part["notes"] = notes
        part["controls"] = [*setup, *controls, *end]
    score.setdefault("decisions", []).append(
        "Played by the performance layer: dynamics, voicing, rubato and pedalling follow the "
        "phrases, by rule (no random variation)."
    )


def run_composition(
    params: dict[str, Any], progress: Progress, cancelled: Callable[[], bool]
) -> dict[str, Any]:
    try:
        if params.get("revision"):
            from xsample.generation import revise

            return revise.run_revision(params, progress, cancelled)
        return _run(params, progress, cancelled)
    except ChildCancelled as exc:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise Cancelled from exc
    except (ChildFailed, runtime.RuntimeMissing, composer.CompositionError) as exc:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise AudioError(str(exc)) from exc
    except BaseException:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise


def render_part(
    part: dict[str, Any],
    score: dict[str, Any],
    paths: runtime.Paths,
    rate: int,
    midi_path: Path,
    work: Path,
    cancelled: Callable[[], bool],
) -> tuple[Path, float]:
    """One instrument: MIDI, FluidSynth, high-pass. Returns the file and the gain to its level."""
    slug = part["slug"]
    programs = {} if part["channel"] == midi.DRUM_CHANNEL else {part["channel"]: part["program"]}
    midi.write_midi(midi_path, part["notes"], programs, part["controls"])
    options = ["-o", "synth.chorus.active=0", "-o", "synth.reverb.active=1"]
    for key, value in score["reverb"].items():
        options += ["-o", f"synth.reverb.{key}={value}"]
    raw, filtered = work / f"{slug}.raw.wav", work / f"{slug}.hp.wav"
    run_child(
        [paths.fluidsynth, "-n", "-i", "-q", "-F", raw, "-T", "wav", "-O", "float",
         "-r", str(rate), "-g", "0.6", *options, paths.soundfont, midi_path],
        cwd=work, cancelled=cancelled,
    )  # fmt: skip
    run_child(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", raw, "-ac", "2",
         "-af", f"highpass=f={part['highpass_hz']}:poles=2", "-c:a", "pcm_f32le", filtered],
        cwd=work, cancelled=cancelled,
    )  # fmt: skip
    raw.unlink(missing_ok=True)
    loud = mastering.loudness(filtered)["integrated_lufs"]
    if loud is None or loud < -60:
        raise AudioError(f"The {part['name']} part rendered as silence")
    return filtered, float(part["target_lufs"]) - loud


def _blocks(files: list[Path], frames: int) -> Any:
    """The same block of every file in turn, padded with silence up to `frames`."""
    handles = [sf.SoundFile(f) for f in files]
    try:
        for start in range(0, frames, BLOCK):
            n = min(BLOCK, frames - start)
            out = []
            for handle in handles:
                data = handle.read(n, dtype="float32", always_2d=True)
                if len(data) < n:
                    pad = np.zeros((n - len(data), data.shape[1]), np.float32)
                    data = np.vstack([data, pad])
                out.append(data)
            yield start, out
    finally:
        for handle in handles:
            handle.close()


def write_stems(
    files: list[Path], gains_db: list[float], outs: list[Path], mix: Path, frames: int, rate: int
) -> float:
    """Level the parts, leave the mix headroom with one common trim, and write parts and mix.

    Returns the common trim in dB. The last half second of every part fades to exact silence.
    """
    gains = [np.float32(10 ** (g / 20)) for g in gains_db]
    peak = 0.0
    for _start, blocks in _blocks(files, frames):
        total = sum(b * g for b, g in zip(blocks, gains, strict=True))
        peak = max(peak, float(np.abs(total).max(initial=0.0)))
    trim_db = min(0.0, HEADROOM_DBFS - 20 * float(np.log10(max(peak, 1e-9))))
    trim = np.float32(10 ** (trim_db / 20))
    fade = min(rate // 2, frames)
    writers = [
        sf.SoundFile(o, "w", samplerate=rate, channels=2, subtype="PCM_24", format="WAV")
        for o in [*outs, mix]
    ]
    try:
        for start, blocks in _blocks(files, frames):
            n = len(blocks[0])
            tail = np.clip((frames - np.arange(start, start + n)) / fade, 0.0, 1.0)
            ramp = tail.astype(np.float32)[:, None]
            total = np.zeros((n, 2), np.float32)
            for writer, block, gain in zip(writers, blocks, gains, strict=False):
                data = block * (gain * trim) * ramp
                writer.write(data)
                total += data
            writers[-1].write(total)
    finally:
        for writer in writers:
            writer.close()
    return trim_db


def _run(
    params: dict[str, Any], progress: Progress, cancelled: Callable[[], bool]
) -> dict[str, Any]:
    started = time.monotonic()
    project = Path(params["project_dir"])
    paths = runtime.Paths(Path(params["data_dir"]))
    rate = int(params["sample_rate"])
    folder = take_dir(project, params["run_id"])
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    (folder / "stems").mkdir(exist_ok=True)
    (folder / "midi").mkdir(exist_ok=True)

    def check() -> None:
        if cancelled():
            raise ChildCancelled

    spec = spec_from(params)
    progress(0.02, "Writing the score")
    score = composer.compose(spec)
    if params.get("performance") == "phrased":
        apply_performance(score, sung=spec.form == "song")
    runtime.verify_file(paths.soundfont, runtime.SOUNDFONT_PINNED, check)
    frames = round(score["total_s"] * rate)
    playing = [p for p in score["parts"] if p["notes"]]
    if not playing:
        raise AudioError("No instrument has anything to play in this piece")
    files, gains = [], []
    for index, part in enumerate(playing):
        check()
        progress(0.05 + 0.75 * index / len(playing), f"Rendering {part['name'].lower()}")
        file, gain = render_part(
            part, score, paths, rate, folder / "midi" / f"{part['slug']}.mid", work, cancelled
        )
        files.append(file)
        gains.append(gain)
    check()
    progress(0.82, "Levelling and mixing the parts")
    outs = [folder / "stems" / f"{p['slug']}.wav" for p in playing]
    mix = folder / TAKE_AUDIO
    trim_db = write_stems(files, gains, outs, mix, frames, rate)
    check()
    progress(0.93, "Measuring the result")
    measurements = post.measure(mix)
    loudness = mastering.loudness(mix)
    parts = []
    for part, out, gain in zip(playing, outs, gains, strict=True):
        parts.append({
            "slug": part["slug"], "name": part["name"], "file": f"stems/{out.name}",
            "midi": f"midi/{part['slug']}.mid", "notes": len(part["notes"]),
            "program": part["program"], "gain_db": round(gain + trim_db, 2),
            "target_lufs": part["target_lufs"], "highpass_hz": part["highpass_hz"],
            "pan": part["pan"], "reverb_send": part["reverb_send"],
            "measurements": post.measure(out),
        })  # fmt: skip
    notes = list(score["decisions"])
    actual = score["total_s"]
    if abs(actual - spec.duration_s) > 1.0:
        notes.append(
            f"The piece is {actual:.0f} s, not {spec.duration_s:.0f} s: it ends on a whole "
            "number of bars with a held final chord."
        )
    stored = {
        **{k: v for k, v in score.items() if k != "parts"},
        "spec": {**params_spec(params)},
        "parts": [
            {**{k: v for k, v in p.items() if k not in ("notes", "controls")},
             "notes": [[round(n.start, 4), round(n.duration, 4), n.pitch, n.velocity]
                       for n in p["notes"]],
             "controls": [[round(c.time, 4), c.controller, c.value] for c in p["controls"]]}
            for p in score["parts"]
        ],
    }  # fmt: skip
    (folder / SCORE).write_text(json.dumps(stored), "utf-8")
    wall = time.monotonic() - started
    runtime.record_timing(paths, TIMING_KEY, measurements["duration_s"], wall)
    meta: dict[str, Any] = {
        "id": params["run_id"],
        "task": "composition",
        "engine": "composer",
        "title": spec.title,
        "prompt": params.get("prompt", ""),
        "lyrics": "",
        "instrument": None,
        "vocal_kind": None,
        "fidelity": 1.0,
        "fidelity_mapping": "not used: there is no recording to preserve",
        "seed": spec.seed,
        "source_id": None,
        "reference_source_id": None,
        "device": "cpu",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": notes,
        "model": {
            "name": ENGINE_NAME,
            "kind": ENGINE_KIND,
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
            "common_trim_db": round(trim_db, 2),
            "loudness": loudness,
        },
        "parts": parts,
        "measurements": measurements,
        "timings": {"wall_s": round(wall, 1), "audio_s": measurements["duration_s"]},
        "file": TAKE_AUDIO,
    }
    shutil.rmtree(work, ignore_errors=True)
    (folder / TAKE_META).write_text(json.dumps(meta, indent=1), "utf-8")
    progress(1.0, "Done")
    return {"run_id": params["run_id"], "take": meta}


def params_spec(params: dict[str, Any]) -> dict[str, Any]:
    keys = ("title", "style", "bpm", "tonic", "mode", "duration_s", "instruments", "seed")
    return {**{k: params[k] for k in keys}, "form": params.get("form") or "auto"}
