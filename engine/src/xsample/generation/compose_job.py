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

from xsample.audio import effects, mastering
from xsample.audio.errors import AudioError, Cancelled
from xsample.audio.ffmpeg import find_tool
from xsample.generation import composer, instruments, midi, post, runtime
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
RING_OUT_S = 3.0
FADE_S = 1.5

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
        if params.get("arrangement"):
            from xsample.generation import arrange_job

            return arrange_job.run_arrangement(params, progress, cancelled)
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
    renderer: str = "soundfont",
) -> tuple[Path, float]:
    """One instrument: MIDI, a renderer, high-pass. Returns the file and the gain to its level.

    `soundfont`: FluidSynth with its own reverb (as before). `salamander`: sfizz renders the
    piano dry and `room` adds X-Sample's deterministic reverb (effects.py) for the part's
    reverb send, since sfizz has no send reverb (ADR-0033)."""
    slug = part["slug"]
    programs = {} if part["channel"] == midi.DRUM_CHANNEL else {part["channel"]: part["program"]}
    controls = list(part["controls"])
    if renderer == "salamander":
        # sfizz stops at the MIDI file's end; FluidSynth renders on until the voices die out.
        # A late no-op event gives sfizz the same ring-out (the mix is cut at the piece's end).
        last = max([c.time for c in controls] + [x.start + x.duration for x in part["notes"]])
        controls.append(midi.Control(last + RING_OUT_S, 7, 100, part["channel"]))
    midi.write_midi(midi_path, part["notes"], programs, controls)
    raw, filtered = work / f"{slug}.raw.wav", work / f"{slug}.hp.wav"
    if renderer == "salamander":
        ipaths = instruments.InstrumentPaths(paths.data_dir)
        dry = work / f"{slug}.dry.wav"
        run_child(
            [ipaths.sfizz_render, "--sfz", ipaths.salamander_sfz, "--midi", midi_path,
             "--wav", dry, "-s", str(rate), "--use-eot"],
            cwd=work, cancelled=cancelled,
        )  # fmt: skip
        reverb = score["reverb"]
        room(dry, raw, rate, float(reverb["room-size"]), sfizz_reverb_mix(part, reverb))
        dry.unlink(missing_ok=True)
    elif renderer == "soundfont":
        options = ["-o", "synth.chorus.active=0", "-o", "synth.reverb.active=1"]
        for key, value in score["reverb"].items():
            options += ["-o", f"synth.reverb.{key}={value}"]
        run_child(
            [paths.fluidsynth, "-n", "-i", "-q", "-F", raw, "-T", "wav", "-O", "float",
             "-r", str(rate), "-g", "0.6", *options, paths.soundfont, midi_path],
            cwd=work, cancelled=cancelled,
        )  # fmt: skip
    else:
        raise AudioError(f"Unknown instrument renderer '{renderer}'")
    chain = f"highpass=f={part['highpass_hz']}:poles=2"
    if renderer == "salamander":
        # A sampled piano rings far longer than the SoundFont's short looped notes; the piece
        # is cut at its end, so the ring is faded out over the held final chord's last moments
        # instead of being cut off.
        end = float(score["total_s"])
        chain += f",afade=t=out:st={max(0.0, end - FADE_S):.3f}:d={FADE_S}"
    run_child(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", raw, "-ac", "2",
         "-af", chain, "-c:a", "pcm_f32le", filtered],
        cwd=work, cancelled=cancelled,
    )  # fmt: skip
    raw.unlink(missing_ok=True)
    loud = mastering.loudness(filtered)["integrated_lufs"]
    if loud is None or loud < -60:
        raise AudioError(f"The {part['name']} part rendered as silence")
    return filtered, float(part["target_lufs"]) - loud


def pick_renderer(
    part: dict[str, Any], score: dict[str, Any], paths: runtime.Paths, check: Callable[[], None]
) -> str:
    """The renderer wanted for this part if it is installed and verified, else `soundfont`;
    a fallback is written into the score's decisions (never silent)."""
    ipaths = instruments.InstrumentPaths(paths.data_dir)
    wanted = score.get("renderers") or {}
    renderer, why = instruments.choose(part["slug"], wanted, ipaths)
    if renderer != "soundfont":
        try:
            instruments.verify(ipaths, renderer, check)
        except (OSError, ValueError) as exc:
            renderer, why = "soundfont", str(exc)
    if why:
        score.setdefault("decisions", []).append(
            f"{part['name']}: rendered with the SoundFont instead of "
            f"{wanted.get(part['slug'])} ({why})."
        )
    elif renderer == "salamander":
        score.setdefault("decisions", []).append(
            f"{part['name']}: Salamander Grand Piano V3 (sfizz {instruments.SFIZZ_VERSION}), "
            "16 velocity layers with release and resonance samples; X-Sample's reverb."
        )
    return renderer


def renderer_model(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Provenance of the optional renderers a take used (licence and attribution)."""
    used = sorted({p.get("renderer", "soundfont") for p in parts} - {"soundfont"})
    if "salamander" not in used:
        return {}
    return {
        "instruments": {
            "salamander": {
                "sfizz": instruments.SFIZZ_VERSION,
                "sfizz_license": instruments.SFIZZ_LICENSE,
                "library": "Salamander Grand Piano V3 (SFZ, sfzinstruments "
                + instruments.SALAMANDER_COMMIT[:7]
                + ")",
                "library_license": instruments.SALAMANDER_LICENSE,
            }
        }
    }


def sfizz_reverb_mix(part: dict[str, Any], reverb: dict[str, Any]) -> float:
    """Wet level for a dry-rendered part: the part's send (CC91, 0-127) times the score's
    reverb level, as FluidSynth scales its send."""
    return round(float(reverb.get("level", 0.5)) * int(part.get("reverb_send", 40)) / 127, 3)


def room(src: Path, dst: Path, rate: int, size: float, mix: float, seconds: float = 10.0) -> None:
    """Dry + X-Sample's reverb, block by block (overlap-save with the kernel's length of
    history), so memory does not grow with the piece. Writes 32-bit float."""
    fx = {"reverb": {"size": size, "mix": mix}}
    history = effects.history_frames(fx, rate)
    with sf.SoundFile(src) as inp:
        if inp.samplerate != rate:
            raise AudioError(f"sfizz wrote {inp.samplerate} Hz instead of {rate} Hz")
        channels = inp.channels
        with sf.SoundFile(dst, "w", rate, 2, subtype="FLOAT") as out:
            tail = np.zeros((0, 2), np.float32)
            block = int(seconds * rate)
            while True:
                x = inp.read(block, dtype="float32", always_2d=True)
                if len(x) == 0:
                    break
                if channels == 1:
                    x = np.repeat(x, 2, axis=1)
                context = np.vstack([tail, x[:, :2]])
                wet = effects.reverberate(context, rate, fx["reverb"])[len(tail) :]
                out.write(x[:, :2] + wet)
                tail = context[-history:]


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
    if params.get("focus") == "vocal":
        # Room for a singer in the sung sections of the plan (ADR-0034), played by the
        # performance layer (the composer's own playing does not read the re-voiced score).
        from xsample.generation import arrange, performance, phrase_map

        score["spec"] = {"tonic": spec.tonic, "mode": spec.mode}
        planned = phrase_map.from_plan(score["sections"])
        arrange.arrange(score, planned, arrange.Settings())
        apply_performance(score, settings=performance.Settings(vocal_spans=tuple(planned.spans())))
        score["arrangement"] = {"mode": "vocal", "phrase_source": "plan"}
        score.setdefault("decisions", []).append(
            "Vocal focus: in the sung sections the piano and the violin leave the singer's "
            "register (a typical lead register until a vocal is sung)."
        )
    elif params.get("performance") == "phrased":
        apply_performance(score, sung=spec.form == "song")
    score["performance"] = params.get("performance") or "composer"
    score["renderers"] = dict(params.get("renderers") or {})
    runtime.verify_file(paths.soundfont, runtime.SOUNDFONT_PINNED, check)
    frames = round(score["total_s"] * rate)
    playing = [p for p in score["parts"] if p["notes"]]
    if not playing:
        raise AudioError("No instrument has anything to play in this piece")
    files, gains = [], []
    for index, part in enumerate(playing):
        check()
        progress(0.05 + 0.75 * index / len(playing), f"Rendering {part['name'].lower()}")
        part["renderer"] = pick_renderer(part, score, paths, check)
        file, gain = render_part(
            part,
            score,
            paths,
            rate,
            folder / "midi" / f"{part['slug']}.mid",
            work,
            cancelled,
            part["renderer"],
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
            "renderer": part["renderer"], "measurements": post.measure(out),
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
            **renderer_model(playing),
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
