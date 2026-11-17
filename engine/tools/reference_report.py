"""Phase 4C: production measurements of reference recordings and of X-Sample listening tests.

    uv run python tools/reference_report.py --references <folder> --out <folder>
        [--song "v3=<listening folder>"] [--song "v4=<listening folder>"] [--no-models]

Every `*.mp3` in the references folder is measured with `xsample.audio.reference.measure`
(it is only read; decoding happens in a scratch folder), plus tempo from the DSP analyser
and, when the PANNs tagger is installed, its vocal tags (uncalibrated scores). A listening
folder is a test's `listening` folder: its mix, lead and instrumental files are found by name
and the lead-to-band balance is measured from the stems. The report is `report.json` and
`report.md` in --out. These are measurements; listening is the owner's.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from xsample.audio import reference
from xsample.config import default_data_dir

# File name fragments of a listening folder's files (v3 and v4 name them differently).
MIX = ("lead + instrumental", "lead + backing (unmastered)")
MASTER = ("final mix, mastered -14 LUFS.wav",)
LEAD = ("lead vocal, final", "processed lead vocal")
BAND = ("instrumental backing",)


def _find(folder: Path, names: tuple[str, ...]) -> Path | None:
    for path in sorted(folder.glob("*.wav")):
        if any(n in path.name for n in names) and "harmony" not in path.name:
            return path
    return None


def _musical(path: Path, models: Path | None) -> dict[str, Any]:
    """Tempo (DSP analyser) and, with the tagger, vocal tags. Never stored in a project."""
    import soundfile as sf

    from xsample.analysis import run, tagger
    from xsample.audio import mastering

    with_tagger = models is not None and tagger.installed(models)
    try:
        info = sf.info(str(path))
        rate, frames = info.samplerate, info.frames
    except RuntimeError:  # MP3 without libsndfile support: ask FFmpeg via a short decode
        rate = 48000
        frames = int((mastering.ebur128(path)["times_s"] or [0])[-1] * rate)
    result = run.analyze_file(
        path,
        source_id="reference",
        media_sha256="0" * 64,
        sample_rate=rate,
        frames=frames,
        progress=lambda _f, _m: None,
        cancelled=lambda: False,
        tagger_dir=models if with_tagger else None,
    )
    out: dict[str, Any] = {
        "bpm": result.rhythm.bpm,
        "tempo_confidence": round(result.rhythm.confidence, 2),
        "meter": result.rhythm.meter,
        "tempo_note": "DSP analyser; real-audio tempo accuracy is below its targets "
        "(docs/EVALUATION.md); octave errors (half/double) are common",
    }
    vocals = result.vocals
    if getattr(vocals, "status", "") == "available":
        out["vocal_tags"] = [
            {"label": t.label, "score": round(t.score, 2), "status": t.status}
            for t in vocals.tags  # type: ignore[union-attr]
        ]
        out["vocal_tags_note"] = "PANNs tagger scores are not calibrated probabilities"
    else:
        out["vocal_tags"] = None
    return out


def _row(name: str, m: dict[str, Any]) -> str:
    lo, dy, sp, st = m["loudness"], m["dynamics"], m["spectrum"], m["stereo"]

    def f(v: Any) -> str:
        return "—" if v is None else f"{v:.1f}" if isinstance(v, float) else str(v)

    return (
        f"| {name} | {f(m['format']['duration_s'])} | {m['format']['sample_rate']} | "
        f"{f(lo['integrated_lufs'])} | {f(lo['loudness_range_lu'])} | "
        f"{f(lo['short_term_spread_lu'])} | {f(lo['true_peak_dbtp'])} | {f(dy['plr_db'])} | "
        f"{f(dy['crest_factor_db'])} | {dy['clipped_samples']} | {f(sp['low_to_mid_db'])} | "
        f"{f(sp['high_to_mid_db'])} | {f(st.get('side_to_mid_db'))} | "
        f"{f(st.get('correlation'))} |"
    )


HEAD = (
    "| File | s | Hz | LUFS | LRA | ST spread | dBTP | PLR | crest | clipped | low/mid dB | "
    "high/mid dB | side/mid dB | L/R corr |\n" + "|---" * 14 + "|"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--song", action="append", default=[])
    ap.add_argument("--no-models", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = None if args.no_models else default_data_dir() / "models"
    report: dict[str, Any] = {"references": {}, "songs": {}, "unreadable": []}
    for path in sorted(args.references.glob("*.mp3")):
        try:
            m = reference.measure(path, args.out)
        except Exception as exc:
            report["unreadable"].append({"file": path.name, "error": str(exc)[:300]})
            continue
        m["musical"] = _musical(path, models)
        report["references"][path.name] = m
        print(path.name, m["loudness"]["integrated_lufs"], m["musical"]["bpm"])
    for spec in args.song:
        label, folder = spec.split("=", 1)
        listening = Path(folder)
        song: dict[str, Any] = {}
        for key, names in (("mix", MIX), ("master", MASTER), ("lead", LEAD), ("band", BAND)):
            found = _find(listening, names)
            if found is not None:
                song[key] = reference.measure(found, args.out)
        lead, band = _find(listening, LEAD), _find(listening, BAND)
        if lead is not None and band is not None:
            song["vocal_balance"] = reference.vocal_balance(lead, band)
        report["songs"][label] = song
    refs = list(report["references"].values())
    full_mixes = [r for r in refs if (r["spectrum"]["low_to_mid_db"] or -99) > -15]
    summary: dict[str, Any] = {}
    for key, section in (
        ("integrated_lufs", "loudness"),
        ("plr_db", "dynamics"),
        ("loudness_range_lu", "loudness"),
        ("true_peak_dbtp", "loudness"),
        ("side_to_mid_db", "stereo"),
        ("low_to_mid_db", "spectrum"),
        ("high_to_mid_db", "spectrum"),
    ):
        values = [r[section][key] for r in full_mixes if r[section].get(key) is not None]
        if values:
            summary[key] = {
                "min": min(values),
                "median": statistics.median(values),
                "max": max(values),
                "n": len(values),
            }
    report["reference_summary"] = summary
    report["reference_summary_note"] = (
        "full mixes only: files whose low end is more than 15 dB under the mids (a vocal-only "
        "file) are left out of the summary"
    )
    for song in report["songs"].values():
        ref_like = {
            "loudness": {
                "integrated_lufs": summary.get("integrated_lufs", {}).get("median"),
                "true_peak_dbtp": None,
            },
            "dynamics": {"plr_db": summary.get("plr_db", {}).get("median")},
            "spectrum": {
                k: summary.get(k, {}).get("median") for k in ("low_to_mid_db", "high_to_mid_db")
            },
            "stereo": {"side_to_mid_db": summary.get("side_to_mid_db", {}).get("median")},
        }
        if song.get("mix") is not None:
            song["comparison_with_reference_median"] = reference.compare(
                song["mix"],
                ref_like,
                song.get("vocal_balance"),
                [{"id": "lead", "name": "Lead vocal", "gain": 1.0}],
            )
    (args.out / "report.json").write_text(json.dumps(report, indent=1), "utf-8")
    lines = [
        "# Reference analysis (Phase 4C)",
        "",
        "Measurements only. Reference files were read, never modified or copied.",
        "",
        "## References",
        "",
        HEAD,
    ]
    lines += [_row(name, m) for name, m in report["references"].items()]
    lines += [
        "",
        "| File | tempo (DSP) | confidence | vocal tags (uncalibrated) |",
        "|---|---|---|---|",
    ]
    for name, m in report["references"].items():
        mu = m["musical"]
        tags = (
            ", ".join(f"{t['label']} {t['score']} ({t['status']})" for t in mu["vocal_tags"] or [])
            or "tagger not run"
        )
        lines.append(f"| {name} | {mu['bpm']:.1f} | {mu['tempo_confidence']} | {tags} |")
    lines += ["", "Reference summary (full mixes): " + json.dumps(summary), ""]
    for label, song in report["songs"].items():
        lines += [f"## {label}", "", HEAD]
        lines += [_row(k, m) for k, m in song.items() if k in ("mix", "master", "lead", "band")]
        bal = song.get("vocal_balance")
        if bal and bal.get("available"):
            w = bal["lead_minus_band_while_singing_lu"]
            lines += [
                "",
                f"Lead minus band while singing: median {w['median']} LU (p10 {w['p10']}, "
                f"p90 {w['p90']}); phrase level spread {bal['phrase_level_spread_lu']} LU.",
                "",
                "| phrase | lead LUFS | lead - band LU |",
                "|---|---|---|",
            ]
            lines += [
                f"| {p['start_s']}-{p['end_s']} s | {p['lead_lufs']} | {p['lead_minus_band_lu']} |"
                for p in bal["phrases"]
            ]
        comp = song.get("comparison_with_reference_median")
        if comp:
            lines += ["", "Suggestions against the reference median:", ""]
            lines += [f"- {s['text']}" for s in comp["suggestions"]]
        lines.append("")
    lines += [
        "## Measurable vs listening",
        "",
        "Measured: loudness, range, peaks, PLR, crest, spectrum ratios, stereo width and "
        "correlation, lead-to-band balance of X-Sample songs (from their stems), tempo "
        "(DSP, approximate).",
        "",
        "Not measurable here: the references' vocal level (no vocal stems; no commercially "
        "usable separation), and anything about sound quality: naturalness, "
        "intelligibility, emotion, whether harmonies sound doubled, timing feel. Those "
        "need the owner's listening.",
        "",
    ]
    (args.out / "report.md").write_text("\n".join(lines), "utf-8")
    print("wrote", args.out / "report.md")


if __name__ == "__main__":
    main()
