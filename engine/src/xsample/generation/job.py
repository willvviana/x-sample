"""The `generate_audio` job: one generation, from request to a measured take on disk.

A take is `generated/<run_id>/take.wav` (project sample rate, 24-bit) with `take.json`
describing exactly what made it. Takes are not part of the project until the user accepts
one; an accepted take is imported like any other audio and then edited like any other clip.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from xsample.audio.errors import AudioError, Cancelled
from xsample.generation import (
    acestep,
    arranger,
    harmony,
    midi,
    post,
    runtime,
    songwriting,
    vocals,
)
from xsample.generation.proc import ChildCancelled, ChildFailed, run_child
from xsample.project import layout

GENERATED = "generated"
TAKE_AUDIO = "take.wav"
RAW_AUDIO = "raw.wav"
TAKE_META = "take.json"
MODEL_RATE = 48000
MAX_ACESTEP_SECONDS = 480.0  # acestep.cpp caps a request at 600 s of latents

Progress = Callable[[float, str], None]

# What ACE-Step calls each instrument's stem, and words that describe it in the caption.
ACE_TRACKS: dict[str, tuple[str, str]] = {
    "piano": ("keyboard", "expressive acoustic piano accompaniment"),
    "violin": ("strings", "solo violin melody, lyrical and expressive"),
    "cello": ("strings", "solo cello line, warm and legato"),
    "flute": ("woodwinds", "solo flute melody"),
    "strings": ("strings", "soft orchestral string section"),
    "bass": ("bass", "bass line following the harmony"),
    "guitar": ("guitar", "acoustic guitar accompaniment"),
    "synth": ("synth", "warm synthesizer pad"),
    "drums": ("drums", "drum kit groove following the tempo"),
}


def take_dir(project_dir: Path, run_id: str) -> Path:
    # Callers remove this folder; an id like ".." must never name the project itself.
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("invalid generation run id")
    return layout.resolve_inside(project_dir, f"{GENERATED}/{run_id}")


def cleanup(project_dir: Path, run_id: str) -> None:
    """Remove a run that did not finish (its folder has no take.json)."""
    folder = take_dir(project_dir, run_id)
    if folder.is_dir() and not (folder / TAKE_META).is_file():
        shutil.rmtree(folder, ignore_errors=True)


def cover_settings(fidelity: float) -> dict[str, Any]:
    """How fidelity (0.1..1.0) drives ACE-Step's audio-conditioned generation.

    ACE-Step conditions on the source for the first `audio_cover_strength` fraction of its
    denoising steps and is free afterwards. Measured on a real recording (docs/GENERATION.md):
    the similarity of the result to the source falls steadily as the strength falls. From 75%
    fidelity up, the source latents are used directly (`cover-nofsq`), which keeps the
    performance itself; below, the source goes through the model's code bottleneck (`cover`),
    which keeps structure and harmony but lets timbre and arrangement change.
    """
    f = max(0.1, min(1.0, fidelity))
    if f >= 0.75:
        # 0.75 -> 0.55 ... 1.0 -> 0.80 of the steps on the unquantised source
        return {"task_type": "cover-nofsq", "audio_cover_strength": round(0.55 + (f - 0.75), 3)}
    # 0.10 -> 0.20 ... 0.74 -> 1.0 of the steps on the re-encoded source
    strength = min(1.0, 0.2 + (f - 0.1) * 0.8 / 0.64)
    return {"task_type": "cover", "audio_cover_strength": round(strength, 3)}


def stem_level_db(fidelity: float) -> float:
    """Level of an added stem relative to the recording's RMS: quieter at high fidelity."""
    return -(3.0 + 9.0 * max(0.1, min(1.0, fidelity)))


def _density_words(fidelity: float) -> str:
    level = arranger.density_level(fidelity)
    return ("sparse, minimal, supportive", "flowing, melodic", "rich, busy, prominent")[level]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_generation(
    params: dict[str, Any], progress: Progress, cancelled: Callable[[], bool]
) -> dict[str, Any]:
    try:
        return _run(params, progress, cancelled)
    except ChildCancelled as exc:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise Cancelled from exc
    except (ChildFailed, runtime.RuntimeMissing, arranger.ArrangerError) as exc:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise AudioError(str(exc)) from exc
    except BaseException:
        with contextlib.suppress(OSError, ValueError):
            cleanup(Path(params["project_dir"]), params["run_id"])
        raise


def _run(
    params: dict[str, Any], progress: Progress, cancelled: Callable[[], bool]
) -> dict[str, Any]:
    started = time.monotonic()
    project = Path(params["project_dir"])
    paths = runtime.Paths(Path(params["data_dir"]))
    task, engine = params["task"], params["engine"]
    fidelity = float(params.get("fidelity", 0.8))
    rate = int(params["sample_rate"])
    device = params.get("backend", "vulkan")
    folder = take_dir(project, params["run_id"])
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)

    def check() -> None:
        if cancelled():
            raise ChildCancelled

    source = (
        layout.resolve_inside(project, params["media_path"]) if params.get("media_path") else None
    )
    reference = (
        layout.resolve_inside(project, params["reference_media_path"])
        if params.get("reference_media_path")
        else None
    )
    source_frames = int(params["source_frames"]) if params.get("source_frames") else None
    comp = params.get("composition")
    placed: list[vocals.Placed] = []
    if comp is not None and engine == "harmonizer":
        placed = vocals.place(str(params.get("lyrics", "")), comp["sections"])
    elif comp is not None:
        # Vocals over a composition: the parts as they are in the project are the backing.
        placed = vocals.place(str(params.get("lyrics", "")), comp["sections"])
        progress(0.01, "Mixing the parts as the backing")
        files = [layout.resolve_inside(project, c) for c in comp["context"]]
        source = work / "backing.wav"
        source_frames = vocals.mix_parts(files, source, rate, float(comp["common_trim_db"]))
    notes: list[str] = []
    meta: dict[str, Any] = {
        "id": params["run_id"],
        "task": task,
        "engine": engine,
        "prompt": params.get("prompt", ""),
        "lyrics": params.get("lyrics", ""),
        "instrument": params.get("instrument"),
        "vocal_kind": params.get("vocal_kind"),
        "fidelity": fidelity,
        "seed": int(params["seed"]),
        "source_id": params.get("source_id"),
        "reference_source_id": params.get("reference_source_id"),
        "title": params.get("title") or task,
        "created_at": _now(),
    }
    target_frames: int | None = None
    target_rms: float | None = None
    target_peak: float | None = 0.89
    compare_with: Path | None = None
    timing_key: str

    if engine == "harmonizer":
        # A harmony written from the lead take itself (generation/harmony.py), no model.
        if source is None or comp is None:
            raise AudioError("A harmony is written from a lead vocal of the piece")
        progress(0.1, "Following the lead's notes")
        audio, got = sf.read(source, dtype="float32", always_2d=True)
        wanted = {str(n).lower() for n in params.get("harmony_sections") or []}
        chosen = [p for p in placed if p.lines and (not wanted or p.name.lower() in wanted
                                                     or p.part.lower() in wanted)]  # fmt: skip
        if not chosen:
            raise AudioError("None of those sections has lyrics to harmonise")
        check()
        harm, info = harmony.harmonize(
            audio.T, got, int(comp["tonic"]), str(comp["mode"]), vocals.sung_ranges(chosen),
            above=bool(params.get("harmony_above", True)),
        )  # fmt: skip
        raw = work / "harmony.wav"
        sf.write(raw, harm.T, got, subtype="FLOAT")
        meta["model"] = {
            "name": "X-Sample harmonizer",
            "kind": "signal processing of the lead take (pitch tracking + TD-PSOLA); "
            "not a neural model",
            "license": "X-Sample's own code",
        }
        meta["harmony"] = info
        meta["fidelity_mapping"] = "not used: the harmony follows the lead note for note"
        notes.append(
            f"A {info['method']}, in {', '.join(p.name for p in chosen)}, "
            f"{-info['level_db_under_lead']:.0f} dB under the lead. Experimental."
        )
        source_frames = audio.shape[0]
        target_frames = source_frames
        target_peak = None
        device = "cpu"
        timing_key = "harmonizer:cpu"
    elif engine == "arranger":
        if source is None or source_frames is None:
            raise AudioError("The arranger needs a recording to follow")
        context = json.loads(
            layout.resolve_inside(project, params["context_path"]).read_text("utf-8")
        )
        progress(0.1, "Writing the part from the analysis")
        part = arranger.arrange(context, params["instrument"], fidelity, int(params["seed"]))
        midi_path = folder / "part.mid"
        midi.write_midi(midi_path, part.notes, part.programs)
        runtime.verify_file(paths.soundfont, runtime.SOUNDFONT_PINNED, check)
        progress(0.3, "Rendering the instrument")
        raw = work / "raw.wav"
        run_child(
            [
                paths.fluidsynth,
                "-n",
                "-i",
                "-q",
                "-F",
                raw,
                "-T",
                "wav",
                "-O",
                "float",
                "-r",
                str(rate),
                "-g",
                "0.6",
                paths.soundfont,
                midi_path,
            ],
            cwd=work,
            cancelled=cancelled,
        )
        meta["model"] = {
            "name": "X-Sample arranger + FluidSynth",
            "kind": "rule-based arrangement from the analysis, rendered with a SoundFont "
            "(not a neural model)",
            "fluidsynth": runtime.FLUIDSYNTH_VERSION,
            "soundfont": runtime.SOUNDFONT,
            "license": f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
        }
        meta["arrangement"] = part.info
        meta["fidelity_mapping"] = (
            f"density '{part.info['density']}' (sparse at 85-100%, moving at 50-84%, busy below) "
            f"and a level {stem_level_db(fidelity):.1f} dB relative to the recording"
        )
        notes += part.info["notes"]
        target_frames = source_frames
        target_rms = float(params["source_rms"]) * 10 ** (stem_level_db(fidelity) / 20)
        device = "cpu"
        timing_key = "arranger:cpu"
    else:
        attempts = 2 if comp is not None else 1
        for attempt in range(attempts):
            run_params = params
            if attempt:
                run_params = {**params, "seed": (int(params["seed"]) + 7919) % 2**31}
                meta["seed"] = run_params["seed"]
            raw, device, timing_key = _run_acestep(
                run_params,
                paths,
                work,
                source,
                reference,
                fidelity,
                device,
                meta,
                notes,
                progress,
                cancelled,
                check,
            )
            if comp is None:
                break
            # ACE-Step now and then leaves a lyric section (almost) unsung or sings far from
            # the asked voice's range; one more seed (vocals.retry_reason).
            reason = vocals.retry_reason(_raw_measure(raw, placed, comp), str(comp.get("voice")))
            if reason is None:
                break
            if attempt + 1 < attempts:
                notes.append(f"Seed {run_params['seed']}: {reason}; sung again with another seed.")
            else:
                notes.append(f"Seed {run_params['seed']}: {reason} (kept: no attempts left).")
        if comp is not None:
            assert source is not None and source_frames is not None
            target_frames = source_frames
            target_peak = None  # its level is set against the band by gate_and_level
        elif task in ("instrument", "vocals"):
            assert source_frames is not None
            target_frames = source_frames
            target_rms = float(params["source_rms"]) * 10 ** (stem_level_db(fidelity) / 20)
        elif task == "transform":
            target_frames = source_frames
            compare_with = source
        elif reference is not None:
            compare_with = reference

    check()
    progress(0.9, "Measuring the result")
    resampled = raw
    if post.measure(raw)["sample_rate"] != rate:
        resampled = work / "resampled.wav"
        post.ffmpeg_convert(raw, resampled, rate, "pcm_f32le", cancelled)
    requested = float(params.get("duration_s") or 0.0)
    fade = 0.03
    if target_frames is None and requested > 0:
        have = post.measure(resampled)["frames"]
        if have > int((requested + 0.5) * rate):
            target_frames, fade = int(requested * rate), 1.5
            notes.append(
                f"The model wrote {have / rate:.1f} s; it was cut to the requested "
                f"{requested:.0f} s with a fade."
            )
    if comp is not None:
        assert source is not None
        # Silence the voice where the piece has no lyrics, then set its level against the
        # backing inside the sung sections (a lead just under the band, harmonies well under).
        ranges = vocals.sung_ranges(placed)
        lead = params.get("vocal_kind") != "backing"
        edges: list[dict[str, Any]] = []
        riding: list[dict[str, Any]] = []
        if engine != "harmonizer":  # the harmonizer has gated and levelled its part already
            resampled = vocals.gate_and_level(
                resampled, source, work / "gated.wav", ranges,
                vocals.LEAD_LEVEL_LU if lead else vocals.BACKING_LEVEL_LU, edges, riding,
                [p.start_s for p in placed],
            )  # fmt: skip
        meta["composition"] = {
            "composition_id": comp["composition_id"],
            "sections": [
                {"name": p.name, "start_s": p.start_s, "end_s": p.end_s, "lines": p.lines}
                for p in placed
            ],
            "sung_ranges": ranges,
            "gate_edges": edges,
            "level_ride": riding,
            "bpm": params.get("bpm"),
            "key": params.get("keyscale"),
        }
        meta["place_at"] = int(comp["place_at"])
    elif task == "vocals" and params.get("song_window"):
        from xsample.generation.song_window import Window

        window = Window.model_validate(params["song_window"])
        assert source is not None
        riding = []
        resampled = vocals.gate_and_level(
            resampled,
            source,
            work / "gated.wav",
            [(window.start_s, window.end_s)],
            vocals.BACKING_LEVEL_LU
            if params.get("vocal_kind") == "backing"
            else vocals.LEAD_LEVEL_LU,
            ride_report=riding,
            strict_edges=True,
        )
        meta["level_ride"] = riding
        meta["fidelity_mapping"] = "Original backing unchanged. Vocal level follows active phrases."
        target_rms = target_peak = None
    out = folder / TAKE_AUDIO
    measurements = post.finish_take(
        resampled,
        out,
        target_frames=target_frames,
        target_rms=target_rms,
        target_peak=None if target_rms is not None else target_peak,
        fade_out_s=fade,
    )
    if measurements["silent_fraction"] > 0.9 and comp is None:
        raise AudioError("The model produced (almost) only silence; nothing was added")
    if comp is not None:
        audio, got = sf.read(out, dtype="float32", always_2d=True)
        meta["vocal_measurements"] = vocals.measure(
            audio.T, got, int(comp["tonic"]), str(comp["mode"]), placed
        )
        sung = [s["voiced_fraction"] for s in meta["vocal_measurements"]["sections"]
                if s["lines"]]  # fmt: skip
        if not sung or max(sung) < 0.1:
            raise AudioError("The model sang (almost) nothing where the lyrics are")
    if compare_with is not None:
        meta["similarity_to_source"] = post.similarity(compare_with, out)
    wall = time.monotonic() - started
    runtime.record_timing(paths, timing_key, measurements["duration_s"], wall)
    meta.update(
        {
            "device": device,
            "notes": notes,
            "measurements": measurements,
            "timings": {"wall_s": round(wall, 1), "audio_s": measurements["duration_s"]},
            "file": TAKE_AUDIO,
        }
    )
    if comp is not None and engine == "acestep":
        # The model's own output, before the gate and the level: what a listener compares the
        # take with when a vocal sounds wrong (Phase 4B diagnosis). Removed with the take.
        shutil.copyfile(raw, folder / RAW_AUDIO)
        meta["raw_file"] = RAW_AUDIO
    shutil.rmtree(work, ignore_errors=True)
    (folder / TAKE_META).write_text(json.dumps(meta, indent=1), "utf-8")
    progress(1.0, "Done")
    return {"run_id": params["run_id"], "take": meta}


def _raw_measure(raw: Path, placed: list[vocals.Placed], comp: dict[str, Any]) -> dict[str, Any]:
    """Pitch and placement of a raw (not yet gated) vocal stem."""
    audio, got = sf.read(raw, dtype="float32", always_2d=True)
    return vocals.measure(audio.T, got, int(comp["tonic"]), str(comp["mode"]), placed)


def _run_acestep(
    params: dict[str, Any],
    paths: runtime.Paths,
    work: Path,
    source: Path | None,
    reference: Path | None,
    fidelity: float,
    device: str,
    meta: dict[str, Any],
    notes: list[str],
    progress: Progress,
    cancelled: Callable[[], bool],
    check: Callable[[], None],
) -> tuple[Path, str, str]:
    task = params["task"]
    prompt = str(params.get("prompt", "")).strip()
    lyrics = str(params.get("lyrics", "")).strip()
    request: dict[str, Any] = {"seed": int(params["seed"])}
    for key in ("bpm", "keyscale", "timesignature"):
        if params.get(key):
            request[key] = params[key]
    src_audio: Path | None = None
    ref_audio: Path | None = None
    use_lm = False
    dit = runtime.DIT_TURBO

    def prepare(path: Path, name: str, max_seconds: float | None = None) -> Path:
        dst = work / name
        post.ffmpeg_convert(path, dst, MODEL_RATE, "pcm_s16le", cancelled, max_seconds)
        return dst

    if lyrics and params.get("song_window"):
        from xsample.generation import song_window

        margins = song_window.Window.model_validate(params["song_window"])
        # The CPU lead sees only the middle excerpt. Full-song timestamps would
        # ask it for a second instrumental intro inside the singing window.
        if task != "vocals" or not params.get("cpu_cover"):
            lyrics, direction = song_window.guide(lyrics, margins)
            prompt = f"{prompt}. {direction}"
        meta["song_window"] = margins.model_dump()
        notes.append("Intro/outro times are estimated guidance. Check the sung take by ear.")
    if task == "music":
        vocal = bool(lyrics)
        request.update(
            {
                "caption": prompt if vocal else f"{prompt}, instrumental",
                "lyrics": lyrics or "[Instrumental]",
                "duration": float(params["duration_s"]),
            }
        )
        if vocal:
            request["vocal_language"] = params.get("vocal_language") or "en"
        if reference is not None:
            request.update(cover_settings(fidelity))
            src_audio = prepare(reference, "reference.wav", float(params["duration_s"]))
            if request["task_type"] == "cover-nofsq":
                ref_audio = src_audio
            meta["fidelity_mapping"] = (
                f"reference conditioning: {request['task_type']} with "
                f"audio_cover_strength {request['audio_cover_strength']} (the fraction of "
                "denoising steps that follow the reference)"
            )
        else:
            request["task_type"] = "text2music"
            use_lm = True
            meta["fidelity_mapping"] = "not used: there is no recording to preserve"
    elif task == "transform":
        assert source is not None
        request.update(cover_settings(fidelity))
        request.update({"caption": prompt, "lyrics": lyrics or "[Instrumental]"})
        if lyrics:
            request["vocal_language"] = params.get("vocal_language") or "en"
        src_audio = prepare(source, "source.wav")
        if request["task_type"] == "cover-nofsq":
            ref_audio = src_audio
        meta["fidelity_mapping"] = (
            f"{request['task_type']} with audio_cover_strength "
            f"{request['audio_cover_strength']} (the fraction of denoising steps that follow "
            "the original)"
        )
    else:  # instrument or vocals: a new stem written over the recording (lego)
        assert source is not None
        dit = runtime.DIT_BASE
        words = _density_words(fidelity)
        if task == "instrument":
            track, description = ACE_TRACKS[params["instrument"]]
            caption = f"{description}, {words}" + (f", {prompt}" if prompt else "")
            request["lyrics"] = "[Instrumental]"
        else:
            backing = params.get("vocal_kind") == "backing"
            track = "backing_vocals" if backing else "vocals"
            base = (
                "soft background vocal harmonies, layered, airy"
                if backing
                else "expressive lead singing voice, clear and in tune"
            )
            caption = base + (f", {prompt}" if prompt else "")
            request["lyrics"] = lyrics
            comp = params.get("composition")
            if comp is not None:
                placed = vocals.place(lyrics, comp["sections"])
                request["lyrics"] = vocals.ace_lyrics(placed)
                caption = vocals.caption(
                    "backing" if backing else "lead", comp.get("voice", "any"),
                    str(comp["style"]), float(params.get("bpm") or 0),
                    str(params.get("keyscale") or ""), prompt,
                )  # fmt: skip
            request["vocal_language"] = params.get("vocal_language") or "en"
            request["guidance_scale"] = vocals.GUIDANCE
        request.update({"task_type": "lego", "track": track, "caption": caption})
        src_audio = prepare(source, "source.wav")
        meta["fidelity_mapping"] = (
            "ACE-Step's stem generation has no preservation parameter (the recording itself "
            f"is never altered). Fidelity sets the wording of the request ('{words}') and the "
            f"stem's level, {stem_level_db(fidelity):.1f} dB relative to the recording."
        )
    cpu_home = os.environ.get("XSAMPLE_ACE_CPU_HOME")
    if (
        params.get("cpu_cover")
        and cpu_home
        and device == "cpu"
        and task in ("music", "vocals")
        and src_audio is not None
    ):
        home = Path(cpu_home)
        python = home / ".venv/Scripts/python.exe"
        helper = Path(__file__).resolve().parents[3] / "tools/ace_cpu.py"
        if not home.is_absolute() or not python.is_file() or not helper.is_file():
            raise AudioError("Invalid optional ACE-Step CPU installation")
        progress(0.12, "Rendering reference with local ACE-Step 1.5 on CPU")
        payload = {**request, "src_audio": str(src_audio)}
        if ref_audio is not None:
            payload["reference_audio"] = str(ref_audio)
        stem = task == "vocals"
        name = "cpu-vocals" if stem else "cpu-cover"
        argv: list[str | Path] = [python, helper, work]
        offset = 0
        if stem:
            # Limit the model context to the lyric window and restore the timeline afterwards.
            from xsample.generation.song_window import Window

            region = Window.model_validate(params["song_window"])
            offset = round(region.start_s * MODEL_RATE)
            stop = round(region.end_s * MODEL_RATE)
            band, _ = sf.read(src_audio, start=offset, stop=stop, dtype="float32")
            clip = work / "band-window.wav"
            sf.write(clip, band, MODEL_RATE, subtype="PCM_24")
            payload.update(
                src_audio=str(clip), duration=len(band) / MODEL_RATE, lyrics=params["lyrics"]
            )
            payload.pop("track", None)
            argv.append("vocals")
        spec = work / f"{name}.json"
        spec.write_text(json.dumps(payload), encoding="utf8")
        try:
            run_child(argv, cwd=home, cancelled=cancelled)
        finally:
            spec.unlink(missing_ok=True)
        output = work / f"{name}.wav"
        if stem:
            import numpy as np

            voice, rate = sf.read(output, dtype="float32", always_2d=True)
            if rate != MODEL_RATE:
                raise AudioError("Unexpected ACE-Step sample rate")
            aligned = work / "aligned.wav"
            sf.write(aligned, np.pad(voice, ((offset, 0), (0, 0))), rate, subtype="FLOAT")
            output = aligned
        meta["model"] = {
            "name": "ACE-Step 1.5",
            "dit": "acestep-v15-base" if stem else "acestep-v15-turbo",
            "runtime": "ACE-Step Python CPU",
            "license": runtime.ACESTEP_LICENSE,
        }
        meta["request"] = request
        return output, "cpu", "base-python:cpu" if stem else "turbo-python:cpu"

    request["synth_model"] = dit

    names = [runtime.TEXT_ENCODER, runtime.VAE, dit] + ([runtime.LM] if use_lm else [])
    progress(0.01, "Verifying model files")
    acestep.verify_models(paths, names, check)

    lm_device: str | None = None
    if use_lm:
        lm_request = {**request, "use_cot_caption": False, "lm_mode": "generate"}
        try:
            planned, lm_device, lm_notes = acestep.run_lm(
                paths,
                work,
                lm_request,
                device,
                lambda f, m: progress(0.02 + 0.13 * f, m),
                cancelled,
            )
            notes += lm_notes
            codes = str(planned.get("audio_codes", ""))
            want = float(params["duration_s"]) * 5.0  # the LM writes 5 codes per second
            have = len([c for c in codes.split(",") if c.strip()])
            if codes and abs(have - want) <= max(10.0, 0.15 * want):
                request["audio_codes"] = codes
            elif codes:
                notes.append(
                    f"The language model planned {have / 5:.0f} s instead of the requested "
                    f"{want / 5:.0f} s; its plan was not used."
                )
        except ChildFailed as exc:
            notes.append(f"The language model step failed ({exc}); audio was generated without it.")

    wav, used, synth_notes = acestep.run_synth(
        paths,
        work,
        request,
        device,
        lambda f, m: progress(0.15 + 0.73 * f, m),
        cancelled,
        src_audio=src_audio,
        ref_audio=ref_audio,
    )
    notes += synth_notes
    meta["model"] = {
        "name": "ACE-Step 1.5",
        "kind": "generative audio model (diffusion transformer)",
        "dit": dit,
        "language_model": runtime.LM if "audio_codes" in request else None,
        "language_model_device": lm_device,
        "runtime": f"acestep.cpp {runtime.ACESTEP_COMMIT[:7]}",
        "license": runtime.ACESTEP_LICENSE,
    }
    meta["request"] = {k: v for k, v in request.items() if k != "audio_codes"}
    variant = "turbo" if dit == runtime.DIT_TURBO else "base"
    return wav, used, f"{variant}:{used}"


def write_lyrics(
    params: dict[str, Any], progress: Progress, cancelled: Callable[[], bool]
) -> dict[str, Any]:
    """Lyrics (with section tags) from a description, written by ACE-Step's language model."""
    paths = runtime.Paths(Path(params["data_dir"]))
    work = Path(params["work_dir"])
    work.mkdir(parents=True, exist_ok=True)

    def check() -> None:
        if cancelled():
            raise ChildCancelled

    try:
        progress(0.01, "Verifying model files")
        acestep.verify_models(paths, [runtime.LM], check)
        request = {
            "caption": params["prompt"],
            "lm_mode": "inspire",
            "vocal_language": params.get("vocal_language") or "en",
        }
        if params.get("seed") is not None:
            request["seed"] = int(params["seed"])
        started = time.monotonic()
        result, device, notes = acestep.run_lm(
            paths,
            work,
            request,
            params.get("backend", "vulkan"),
            lambda f, m: progress(0.05 + 0.9 * f, m),
            cancelled,
            check_fields=("lyrics",),
        )
        runtime.record_timing(paths, f"lm:{device}", 60.0, time.monotonic() - started)
    except ChildCancelled as exc:
        raise Cancelled from exc
    except (ChildFailed, runtime.RuntimeMissing) as exc:
        raise AudioError(str(exc)) from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)
    text = str(result.get("lyrics", "")).strip()
    check_ = songwriting.scripture_check(text)
    inspired = str(params.get("inspired_by") or "").strip()
    return {
        "lyrics": text,
        "provenance": {
            **check_,
            "inspired_by": inspired or None,
            "note": (f"Original lyrics inspired by {inspired}; " if inspired else "")
            + (
                "lines that use Scripture wording are listed."
                if check_["quoted_lines"]
                else "no well-known Scripture wording found."
            ),
        },
        "description": str(result.get("caption", "")).strip(),
        "bpm": result.get("bpm"),
        "keyscale": result.get("keyscale"),
        "device": device,
        "notes": notes,
        "model": {
            "name": "ACE-Step 1.5 language model",
            "file": runtime.LM,
            "license": runtime.ACESTEP_LICENSE,
        },
    }
