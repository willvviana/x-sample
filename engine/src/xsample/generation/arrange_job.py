"""A vocal-first (or instrumental) arrangement of a composition, as a take (ADR-0034).

The piece is written again from its stored spec (the composer is deterministic: the same notes,
key, tempo and harmony), then:

- mode "instrumental": played and rendered as written (the accepted instrumental sound);
- mode "vocal": the piano and the violin are re-voiced around the singer's phrase map
  (`arrange.py`), played by the performance layer with the phrases as the vocal spans, and
  given the vocal-first mix (`vocal_mix.step_back`).

Both versions are rendered with the same renderers and the same levels (the parts' gains come
from the score as written), so whatever the arrangement takes away stays quieter instead of
being turned back up. The take holds every part, the phrase map, the arrangement report and
the before/after indicators; accepting it puts each part in place of the part it replaces (the
previous versions stay in the project for undo). Nothing in the project changes before that.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio import mastering
from xsample.generation import (
    arrange,
    compose_job,
    composer,
    performance,
    phrase_map,
    post,
    revise,
    runtime,
    vocal_mix,
    vocals,
)
from xsample.generation.job import TAKE_AUDIO, TAKE_META, take_dir
from xsample.generation.proc import ChildCancelled
from xsample.project import layout

PHRASE_MAP = "phrase_map.json"


def _settings(a: dict[str, Any]) -> arrange.Settings:
    return arrange.Settings(
        mode=str(a.get("mode", "vocal")),
        piano_under_voice=float(a.get("piano_under_voice", 0.5)),
        violin_under_voice=str(a.get("violin_under_voice", "sustain")),
        violin_answers=bool(a.get("violin_answers", True)),
        reduce_melody_sections=tuple(a.get("reduce_melody_sections") or ()),
    )


def mix_amounts(vocal_front: float) -> tuple[float, float]:
    """(broadband dB, presence-band dB) an instrument steps back by while the singer sings."""
    vf = max(0.0, min(1.0, vocal_front))
    return round(0.5 + 1.5 * vf, 2), round(1.0 + 4.0 * vf, 2)


def _trim(files: list[Path], gains_db: list[float], frames: int) -> float:
    gains = [np.float32(10 ** (g / 20)) for g in gains_db]
    peak = 0.0
    for _start, blocks in compose_job._blocks(files, frames):
        total = sum(b * g for b, g in zip(blocks, gains, strict=True))
        peak = max(peak, float(np.abs(total).max(initial=0.0)))
    return min(0.0, compose_job.HEADROOM_DBFS - 20 * float(np.log10(max(peak, 1e-9))))


def _phrase_map(a: dict[str, Any], score: dict[str, Any], rate: int) -> phrase_map.PhraseMap:
    lead = a.get("lead_media")
    if not lead:
        return phrase_map.from_plan(score["sections"])
    audio, sr = sf.read(lead, dtype="float32", always_2d=True)
    placed = None
    try:
        placed = vocals.place(str(a.get("lyrics") or ""), score["sections"])
    except vocals.LyricsError:
        placed = None
    return phrase_map.from_audio(audio.T, sr, score["sections"], placed,
                                 float(a.get("lead_offset_s", 0.0)))  # fmt: skip


def run_arrangement(
    params: dict[str, Any], progress: Callable[[float, str], None], cancelled: Callable[[], bool]
) -> dict[str, Any]:
    started = time.monotonic()
    a = params["arrangement"]
    project = Path(params["project_dir"])
    paths = runtime.Paths(Path(params["data_dir"]))
    rate = int(params["sample_rate"])
    folder = take_dir(project, params["run_id"])
    work = folder / "work"
    for sub in (work, work / "written", folder / "stems", folder / "midi"):
        sub.mkdir(parents=True, exist_ok=True)

    def check() -> None:
        if cancelled():
            raise ChildCancelled

    settings = _settings(a)
    base = json.loads(layout.resolve_inside(project, a["base_score"]).read_text("utf-8"))
    spec = revise.spec_of(base)
    progress(0.03, "Writing the piece again from its score")
    score = composer.compose(spec)
    if abs(score["total_s"] - float(base["total_s"])) > 1e-6:
        raise composer.CompositionError("The piece no longer matches its stored score")
    score["spec"] = revise.spec_dict(spec)
    score["renderers"] = dict(a.get("renderers") or base.get("renderers") or {})
    vocal = settings.mode == "vocal"
    played_as = "phrased" if vocal else str(a.get("performance") or "phrased")
    progress(0.06, "Mapping the singer's phrases" if vocal else "Preparing the parts")
    pmap = _phrase_map(a, score, rate) if vocal else phrase_map.PhraseMap([], [])
    check()
    sung = spec.form == "song"
    before = copy.deepcopy(score)
    if played_as == "phrased":
        compose_job.apply_performance(before, sung=sung)
    report = arrange.arrange(score, pmap, settings)
    if vocal:
        room = performance.Settings(vocal_spans=tuple(pmap.spans()),
                                    vocal_room=16.0 * settings.piano_under_voice)  # fmt: skip
        compose_job.apply_performance(score, settings=room)
    elif played_as == "phrased":
        compose_job.apply_performance(score, sung=sung)
    playing = [(b, p) for b, p in zip(before["parts"], score["parts"], strict=True) if b["notes"]]
    frames = round(score["total_s"] * rate)
    files_before, files, gains = [], [], []
    broadband, presence = mix_amounts(float(a.get("vocal_front", 0.5)))
    mixes: dict[str, Any] = {}
    for index, (old, part) in enumerate(playing):
        check()
        progress(0.1 + 0.6 * index / len(playing), f"Rendering the {part['name'].lower()}")
        renderer = compose_job.pick_renderer(part, score, paths, check)
        part["renderer"] = old["renderer"] = renderer
        slug = part["slug"]
        written, gain = compose_job.render_part(
            old,
            before,
            paths,
            rate,
            work / f"{slug}.written.mid",
            work / "written",
            cancelled,
            renderer,
        )
        files_before.append(written)
        gains.append(gain)
        if not vocal:
            files.append(written)
            continue
        played, _ = compose_job.render_part(
            part, score, paths, rate, folder / "midi" / f"{slug}.mid", work, cancelled, renderer
        )
        if pmap.phrases and float(a.get("vocal_front", 0.5)) > 0:
            shaped = work / f"{slug}.vocal-first.wav"
            extra = 1.0 if slug == "violin" else 0.0  # the violin shares the voice's register
            mixes[slug] = vocal_mix.step_back(played, shaped, pmap.spans(), broadband,
                                              presence + extra)  # fmt: skip
            played = shaped
        files.append(played)
    check()
    progress(0.75, "Levelling the parts")
    trim = _trim(files_before, gains, frames)
    outs = [folder / "stems" / f"{p['slug']}.wav" for _o, p in playing]
    for src, dst, gain in zip(files, outs, gains, strict=True):
        revise._write_part(src, dst, gain + trim, frames, rate)
    before_outs = []
    if vocal:
        for src, (_o, p), gain in zip(files_before, playing, gains, strict=True):
            dst = work / f"{p['slug']}.as-written.wav"
            revise._write_part(src, dst, gain + trim, frames, rate)
            before_outs.append(dst)
    check()
    progress(0.85, "Measuring")
    lead = Path(a["lead_media"]) if a.get("lead_media") else None
    with_lead = lead is not None and float(a.get("lead_offset_s", 0.0)) == 0.0
    mix = folder / TAKE_AUDIO
    revise._mix([*outs, *([lead] if with_lead and lead else [])], mix, frames, rate)
    indicators: dict[str, Any] = {}
    if vocal and lead is not None and pmap.phrases:
        indicators = {
            "masking_before": vocal_mix.masking(lead, before_outs, pmap),
            "masking_after": vocal_mix.masking(lead, outs, pmap),
            "notes_before": vocal_mix.collisions(
                {p["slug"]: p["notes"] for p in before["parts"] if p["notes"]}, pmap),
            "notes_after": vocal_mix.collisions(
                {p["slug"]: p["notes"] for p in score["parts"] if p["notes"]}, pmap),
        }  # fmt: skip
    (folder / PHRASE_MAP).write_text(json.dumps(pmap.to_json()), "utf-8")
    stored = {
        **{k: v for k, v in score.items() if k != "parts"},
        "performance": played_as,
        "arrangement": {**{k: a.get(k) for k in ("mode", "piano_under_voice", "violin_under_voice",
                                                   "violin_answers", "reduce_melody_sections",
                                                   "vocal_front")},
                        "base_score": a["base_score"]},
        "parts": [
            {**{k: v for k, v in p.items() if k not in ("notes", "controls")},
             "notes": [[round(n.start, 4), round(n.duration, 4), n.pitch, n.velocity]
                       for n in p["notes"]],
             "controls": [[round(c.time, 4), c.controller, c.value] for c in p["controls"]]}
            for p in score["parts"]
        ],
    }  # fmt: skip
    (folder / compose_job.SCORE).write_text(json.dumps(stored), "utf-8")
    for leftover in sorted(work.rglob("*"), reverse=True):
        if leftover.is_file():
            leftover.unlink(missing_ok=True)
        else:
            leftover.rmdir()
    work.rmdir()
    measurements = post.measure(mix)
    wall = time.monotonic() - started
    label = (
        "Vocal-first arrangement" if vocal else "Instrumental arrangement"
    ) + f" of {base['spec']['title']}"
    notes = [
        *score.get("decisions", []),
        "Notes, key, tempo and harmony are the stored score's; "
        + ("the piano and the violin are re-voiced around the singer's phrases."
           if vocal else "played and rendered as written."),
    ]  # fmt: skip
    if vocal and pmap.source == "audio":
        notes.append(
            f"{len(pmap.phrases)} sung phrases measured from the lead vocal (estimated timing "
            "and notes: no word or syllable timing is claimed)."
        )
    elif vocal:
        notes.append("No lead vocal yet: the sung sections of the plan were used (estimated).")
    if with_lead:
        notes.append("take.wav includes the lead vocal for listening; accepting replaces only "
                     "the instrument parts.")  # fmt: skip
    meta: dict[str, Any] = {
        "id": params["run_id"],
        "task": "composition_revision",
        "engine": "composer",
        "title": label[:120],
        "prompt": "",
        "lyrics": "",
        "instrument": None,
        "vocal_kind": None,
        "fidelity": 1.0,
        "fidelity_mapping": "not used: the same score, arranged",
        "seed": spec.seed,
        "source_id": None,
        "reference_source_id": None,
        "device": "cpu",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": notes,
        "model": {
            "name": compose_job.ENGINE_NAME,
            "kind": compose_job.ENGINE_KIND,
            "fluidsynth": runtime.FLUIDSYNTH_VERSION,
            "soundfont": runtime.SOUNDFONT,
            "license": f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
            **compose_job.renderer_model([p for _o, p in playing]),
        },
        "composition": {
            "bpm": score["bpm"],
            "key": score["key"],
            "meter": score["meter"],
            "style": score["style"],
            "bars": score["bars"],
            "sections": score["sections"],
            "roles": score["roles"],
            "common_trim_db": a.get("common_trim_db", 0.0),
        },
        "revision": {
            "action": "arrange",
            "mode": settings.mode,
            "base_score": a["base_score"],
            "composition_id": a["composition_id"],
            "replaces": dict(a.get("replaces") or {}),
            "place_at": int(a.get("place_at", 0)),
        },
        "arrangement": {
            "settings": {
                k: a.get(k)
                for k in (
                    "mode",
                    "piano_under_voice",
                    "violin_under_voice",
                    "violin_answers",
                    "reduce_melody_sections",
                    "vocal_front",
                )
            },
            "phrase_source": pmap.source if vocal else None,
            "phrases": len(pmap.phrases),
            "report": {k: v for k, v in report.__dict__.items()},
            "mix": mixes,
            "indicators": indicators,
            "phrase_map": PHRASE_MAP if vocal else None,
        },
        "parts": [
            {
                "slug": p["slug"],
                "name": p["name"],
                "file": f"stems/{out.name}",
                "midi": f"midi/{p['slug']}.mid",
                "notes": len(p["notes"]),
                "program": p["program"],
                "gain_db": round(g + trim, 2),
                "target_lufs": p["target_lufs"],
                "highpass_hz": p["highpass_hz"],
                "pan": p["pan"],
                "reverb_send": p["reverb_send"],
                "renderer": p.get("renderer", "soundfont"),
                "measurements": post.measure(out),
            }
            for (_o, p), out, g in zip(playing, outs, gains, strict=True)
        ],
        "measurements": measurements,
        "loudness": mastering.loudness(mix),
        "timings": {"wall_s": round(wall, 1), "audio_s": measurements["duration_s"]},
        "file": TAKE_AUDIO,
    }
    (folder / TAKE_META).write_text(json.dumps(meta, indent=1), "utf-8")
    return {"take": meta}
