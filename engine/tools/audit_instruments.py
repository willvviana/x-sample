"""Phase 5 audit: why do the composer's parts sound like a MIDI demo? Measurements only.

    uv run python tools/audit_instruments.py --take <composition take folder> --out <report.json>

Two halves:

1. Performance (the score's notes as the composer wrote them, per part): velocity spread and
   whether it follows the phrase or is noise, timing deviation from the beat grid and whether
   it follows the phrase, sustain pedal use, note overlap (legato) on sustained instruments,
   expression (CC11) and vibrato (CC1) events.
2. Samples (the SoundFont the parts are rendered with): for the preset of each part, how many
   distinct recordings it plays, how many velocity layers, the key range each sample covers,
   and the loop length of sustained samples. Read from the SF2 'pdta' chunk, nothing rendered.

Neither half says how anything sounds; they locate the limits.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import struct
from pathlib import Path
from typing import Any

import numpy as np

from xsample.config import default_data_dir

GEN_KEYRANGE, GEN_VELRANGE, GEN_INSTRUMENT, GEN_SAMPLEID = 43, 44, 41, 53


def _chunks(data: bytes, start: int, end: int) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    pos = start
    while pos + 8 <= end:
        cid, size = (
            data[pos : pos + 4].decode("latin-1"),
            struct.unpack("<I", data[pos + 4 : pos + 8])[0],
        )
        if cid == "LIST":
            out[data[pos + 8 : pos + 12].decode("latin-1")] = (pos + 12, pos + 8 + size)
        else:
            out[cid] = (pos + 8, pos + 8 + size)
        pos += 8 + size + (size & 1)
    return out


def sf2_presets(path: Path, wanted: dict[int, str]) -> dict[str, Any]:
    """Samples behind GM bank-0 presets `wanted` (program -> name)."""
    data = path.read_bytes()
    top = _chunks(data, 12, len(data))
    a, b = top["pdta"]
    p = _chunks(data, a, b)

    def records(name: str, fmt: str) -> list[tuple[Any, ...]]:
        s, e = p[name]
        size = struct.calcsize(fmt)
        return [struct.unpack(fmt, data[i : i + size]) for i in range(s, e, size)]

    phdr = records("phdr", "<20sHHHIII")
    pbag, pgen = records("pbag", "<HH"), records("pgen", "<HH")
    inst, ibag, igen = records("inst", "<20sH"), records("ibag", "<HH"), records("igen", "<HH")
    shdr = records("shdr", "<20sIIIIIBbHH")

    def gens(bags: list[Any], gen: list[Any], first: int, last: int) -> list[dict[int, int]]:
        zones = []
        for z in range(first, last):
            g0, g1 = bags[z][0], bags[z + 1][0]
            zones.append({op: amount for op, amount in gen[g0:g1]})
        return zones

    out: dict[str, Any] = {}
    for i, (name, preset, bank, bag, *_rest) in enumerate(phdr[:-1]):
        if bank != 0 or preset not in wanted:
            continue
        samples: dict[str, dict[str, Any]] = {}
        vel_layers: set[tuple[int, int]] = set()
        for pz in gens(pbag, pgen, bag, phdr[i + 1][3]):
            if GEN_INSTRUMENT not in pz:
                continue
            ii = pz[GEN_INSTRUMENT]
            for iz in gens(ibag, igen, inst[ii][1], inst[ii + 1][1]):
                if GEN_SAMPLEID not in iz:
                    continue
                sh = shdr[iz[GEN_SAMPLEID]]
                sname = sh[0].split(b"\0")[0].decode("latin-1")
                lo, hi = iz.get(GEN_KEYRANGE, 0x7F00) & 0xFF, iz.get(GEN_KEYRANGE, 0x7F00) >> 8
                vlo, vhi = iz.get(GEN_VELRANGE, 0x7F00) & 0xFF, iz.get(GEN_VELRANGE, 0x7F00) >> 8
                vel_layers.add((vlo, vhi))
                start, end, loop_s, loop_e, rate = sh[1], sh[2], sh[3], sh[4], sh[5]
                samples[sname] = {
                    "keys": f"{lo}-{hi}",
                    "seconds": round((end - start) / rate, 2),
                    "loop_ms": round((loop_e - loop_s) / rate * 1000, 1)
                    if loop_e > loop_s
                    else None,
                    "rate": rate,
                }
        spans = [
            int(s["keys"].split("-")[1]) - int(s["keys"].split("-")[0]) + 1
            for s in samples.values()
        ]
        out[wanted[preset]] = {
            "preset": name.split(b"\0")[0].decode("latin-1"),
            "distinct_samples": len(samples),
            "velocity_layers": sorted(vel_layers),
            "median_keys_per_sample": statistics.median(spans) if spans else None,
            "median_sample_seconds": statistics.median(s["seconds"] for s in samples.values())
            if samples
            else None,
            "median_loop_ms": statistics.median(
                [s["loop_ms"] for s in samples.values() if s["loop_ms"]] or [0]
            ),
            "samples": samples,
        }
    return out


def performance(score: dict[str, Any]) -> dict[str, Any]:
    bars = score["bar_starts_s"]
    beat = 60.0 / score["bpm"]
    sections = score["sections"]
    out: dict[str, Any] = {}
    for part in score["parts"]:
        notes = part["notes"]  # [start_s, duration_s, pitch, velocity]
        vels = np.array([n[3] for n in notes], float)
        deviations, positions = [], []
        for start, *_ in notes:
            bar = max(0, int(np.searchsorted(bars, start, side="right")) - 1)
            bar_len = (bars[bar + 1] - bars[bar]) if bar + 1 < len(bars) else 4 * beat
            beats = (start - bars[bar]) / bar_len * 4
            grid = round(beats * 4) / 4  # nearest sixteenth
            deviations.append((beats - grid) * bar_len / 4 * 1000)
            positions.append(bar + beats / 4)
        # Does velocity follow the phrase? Correlate with position inside its section and with
        # a two-bar arch; random variation correlates with neither.
        in_section, arch = [], []
        for pos in positions:
            sec = next((s for s in sections if s["first_bar"] - 1 <= pos < s["last_bar"]), None)
            frac = (
                (pos - (sec["first_bar"] - 1)) / (sec["last_bar"] - sec["first_bar"] + 1)
                if sec
                else 0.0
            )
            in_section.append(frac)
            x = (pos % 2) / 2
            arch.append(1 - abs(2 * x - 1))
        dev = np.array(deviations)
        pedal = [c for c in part["controls"] if c[1] == 64]
        expr = [c for c in part["controls"] if c[1] == 11]
        vib = [c for c in part["controls"] if c[1] == 1]
        ordered = sorted(notes)
        overlaps = [
            a[0] + a[1] - b[0] for a, b in itertools.pairwise(ordered) if b[0] - a[0] > 0.05
        ]
        legato = sum(1 for o in overlaps if o > 0) / max(1, len(overlaps))

        def corr(x: list[float], vels: np.ndarray[Any, Any] = vels) -> float | None:
            return (
                round(float(np.corrcoef(vels, x)[0, 1]), 2)
                if len(set(x)) > 1 and vels.std() > 0
                else None
            )

        out[part["slug"]] = {
            "notes": len(notes),
            "velocity": {
                "mean": round(float(vels.mean()), 1),
                "sd": round(float(vels.std()), 1),
                "range": [int(vels.min()), int(vels.max())],
                "distinct_values": len(set(vels.tolist())),
                "corr_with_section_progress": corr(in_section),
                "corr_with_two_bar_arch": corr(arch),
            },
            "timing_ms_from_sixteenth_grid": {
                "sd": round(float(dev.std()), 1),
                "max_abs": round(float(np.abs(dev).max()), 1),
                "lag1_autocorrelation": round(float(np.corrcoef(dev[:-1], dev[1:])[0, 1]), 2)
                if len(dev) > 2 and dev.std() > 0
                else None,
            },
            "sustain_pedal_events": len(pedal),
            "expression_cc11_events": len(expr),
            "vibrato_cc1_events": len(vib),
            "legato_fraction_of_successive_notes": round(legato, 2),
            "median_duration_s": round(statistics.median(n[1] for n in notes), 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    score = json.loads((args.take / "score.json").read_text("utf-8"))
    sf2 = default_data_dir() / "models" / "generaluser-gs" / "GeneralUser-GS.sf2"
    programs = {p["program"]: p["slug"] for p in score["parts"] if p["slug"] != "drums"}
    report = {
        "take": str(args.take),
        "performance": performance(score),
        "soundfont": {
            "file": sf2.name,
            "bytes": sf2.stat().st_size,
            "presets": sf2_presets(sf2, programs),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")
    for slug, perf in report["performance"].items():
        print(slug, json.dumps(perf))
    for slug, info in report["soundfont"]["presets"].items():
        print(slug, {k: v for k, v in info.items() if k != "samples"})


if __name__ == "__main__":
    main()
