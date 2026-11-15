"""Analysis-to-arrangement instrument parts (ADR-0025).

The arranger writes a part for one instrument from what the analysis measured in a recording:
its beat and downbeat positions, its chords and its key. Notes are placed on the measured
beats (in seconds), so the part follows the recording's own timing. The part is then rendered
by FluidSynth with a General MIDI SoundFont.

This is rule-based arrangement, not a neural model, and it is reported as such. It is only as
right as the analysis: a wrong chord gives a wrong accompaniment, which is why the context it
used is returned with the part.

Fidelity (0.1..1.0, preservation of the original) selects how much is added: at high fidelity
the part is sparse (held chords, long notes); lower fidelity adds motion, register and fills.
"""

from __future__ import annotations

import itertools
import random
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any

from xsample.generation.midi import DRUM_CHANNEL, Note

INSTRUMENTS: dict[str, dict[str, Any]] = {
    "piano": {"label": "Piano", "program": 0},
    "violin": {"label": "Violin", "program": 40, "low": 62, "high": 88},
    "cello": {"label": "Cello", "program": 42, "low": 43, "high": 67},
    "flute": {"label": "Flute", "program": 73, "low": 72, "high": 93},
    "strings": {"label": "Strings", "program": 48},
    "bass": {"label": "Bass", "program": 33},
    "guitar": {"label": "Acoustic guitar", "program": 25},
    "synth": {"label": "Synth pad", "program": 89},
    "drums": {"label": "Drums", "program": 0},
}
MELODIC = ("violin", "cello", "flute")

_QUALITIES = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
}
_MAJOR = (0, 2, 4, 5, 7, 9, 11)
_MINOR = (0, 2, 3, 5, 7, 8, 10)
# Used only when no chord was detected: I V vi IV / i VI III VII from the detected key.
_FALLBACK = {
    "major": ((0, "maj"), (7, "maj"), (9, "min"), (5, "maj")),
    "minor": ((0, "min"), (8, "maj"), (3, "maj"), (10, "maj")),
}


class ArrangerError(Exception):
    """The recording's analysis does not give the arranger enough to write a part."""


@dataclass(frozen=True)
class Chord:
    root: int
    quality: str

    @property
    def tones(self) -> tuple[int, ...]:
        return tuple((self.root + i) % 12 for i in _QUALITIES[self.quality])


@dataclass(frozen=True)
class Bar:
    beats: tuple[float, ...]  # beat start times, seconds
    end: float
    chords: tuple[Chord, ...]  # one per beat


@dataclass
class Arrangement:
    notes: list[Note]
    programs: dict[int, int]
    info: dict[str, Any] = field(default_factory=dict)


def density_level(fidelity: float) -> int:
    """0 = sparse (high fidelity), 1 = moving, 2 = busy (low fidelity)."""
    return 0 if fidelity >= 0.85 else 1 if fidelity >= 0.5 else 2


def _beat_times(context: dict[str, Any], notes: list[str]) -> tuple[list[float], float]:
    rate = float(context["sample_rate"])
    duration = float(context["frames"]) / rate
    beats = sorted({b / rate for b in context.get("beats", []) if 0 <= b / rate < duration})
    if len(beats) < 4:
        bpm = float(context.get("bpm") or 0.0)
        if not 30.0 <= bpm <= 300.0:
            bpm = 90.0
            notes.append("No beat grid was found; the part uses a steady 90 bpm from the start")
        else:
            notes.append("Too few beats were found; the part uses a steady grid at the tempo")
        step = 60.0 / bpm
        return [i * step for i in range(int(duration / step) + 1)], duration
    intervals = sorted(b - a for a, b in itertools.pairwise(beats))
    step = intervals[len(intervals) // 2]
    while beats[0] - step >= -1e-6:  # extend the grid over a lead-in the tracker skipped
        beats.insert(0, max(0.0, beats[0] - step))
    while beats[-1] + step < duration:
        beats.append(beats[-1] + step)
    return beats, duration


def _chord_at(context: dict[str, Any], rate: float) -> list[tuple[float, float, Chord]]:
    out = []
    for c in context.get("chords", []):
        if c.get("root") is not None and c.get("quality") in _QUALITIES:
            out.append((c["start"] / rate, c["end"] / rate, Chord(int(c["root"]), c["quality"])))
    return sorted(out, key=lambda x: x[0])


def build_bars(context: dict[str, Any]) -> tuple[list[Bar], dict[str, Any]]:
    """Bars with one chord per beat, from the measured grid and chords."""
    notes: list[str] = []
    rate = float(context["sample_rate"])
    beats, duration = _beat_times(context, notes)
    meter = int(context.get("meter") or 4)
    downs = sorted(d / rate for d in context.get("downbeats", []))
    starts: list[int] = []
    for d in downs:
        i = min(range(len(beats)), key=lambda k: abs(beats[k] - d))
        if abs(beats[i] - d) < 0.12 and (not starts or i > starts[-1]):
            starts.append(i)
    if len(starts) < 2:
        starts = list(range(0, len(beats), meter))
        notes.append(f"No downbeats were found; bars are counted in {meter} from the first beat")
    else:
        first = starts[0]
        while first - meter >= 0:  # bars before the first detected downbeat
            first -= meter
            starts.insert(0, first)
        if starts[0] > 0:
            starts.insert(0, 0)  # a pickup bar
        while starts[-1] + meter < len(beats):
            starts.append(starts[-1] + meter)

    chords = _chord_at(context, rate)
    key_tonic, key_mode = context.get("key_tonic"), context.get("key_mode")
    chord_source = "detected chords"
    if not chords:
        if key_tonic is None or key_mode not in _FALLBACK:
            raise ArrangerError(
                "The analysis found no chords and no key in this recording, so there is "
                "nothing for an instrument part to follow. Analyze the recording first, or "
                "set the key in the analysis panel."
            )
        chord_source = f"a {key_mode} progression in the detected key (no chords were detected)"
        notes.append("No chords were detected; the part uses a common progression in the key")

    chord_starts = [c[0] for c in chords]
    bars: list[Bar] = []
    previous = chords[0][2] if chords else None
    for n, s in enumerate(starts):
        e = starts[n + 1] if n + 1 < len(starts) else len(beats)
        times = tuple(beats[s:e])
        if not times:
            continue
        end = beats[e] if e < len(beats) else duration
        per_beat: list[Chord] = []
        for k, t in enumerate(times):
            if chords:
                nxt = times[k + 1] if k + 1 < len(times) else end
                probe = t + 0.35 * (nxt - t)
                i = bisect_right(chord_starts, probe) - 1
                if i >= 0 and chords[i][1] > probe:
                    previous = chords[i][2]
                assert previous is not None
                per_beat.append(previous)
            else:
                root, quality = _FALLBACK[str(key_mode)][n % 4]
                per_beat.append(Chord((int(key_tonic or 0) + root) % 12, quality))
        bars.append(Bar(times, end, tuple(per_beat)))
    if not bars:
        raise ArrangerError("The recording is too short for an instrument part")

    if key_tonic is not None and key_mode in ("major", "minor"):
        scale = tuple(
            (int(key_tonic) + i) % 12 for i in (_MAJOR if key_mode == "major" else _MINOR)
        )
    else:
        opening = bars[0].chords[0]
        base = _MINOR if opening.quality.startswith("min") else _MAJOR
        scale = tuple((opening.root + i) % 12 for i in base)
        notes.append("No key was detected; the scale is taken from the first chord")
    step = (beats[-1] - beats[0]) / max(1, len(beats) - 1)
    info = {
        "bars": len(bars),
        "beats": len(beats),
        "meter": meter,
        "bpm": round(60.0 / step, 2) if step > 0 else None,
        "chord_source": chord_source,
        "distinct_chords": len({c for b in bars for c in b.chords}),
        "scale": list(scale),
        "notes": notes,
    }
    return bars, info


# --- helpers --------------------------------------------------------------------------------


def _nearest(pc: int, target: int, low: int, high: int) -> int:
    """The pitch with pitch class `pc` closest to `target` inside [low, high]."""
    best = None
    for pitch in range(low, high + 1):
        if pitch % 12 == pc % 12 and (best is None or abs(pitch - target) < abs(best - target)):
            best = pitch
    return best if best is not None else max(low, min(high, target))


def _voicing(chord: Chord, around: list[int] | None, low: int, high: int) -> list[int]:
    """Chord tones near the previous voicing (smooth voice leading)."""
    centre = sum(around) / len(around) if around else (low + high) / 2
    spread = (-4, 0, 4, 8)
    pitches = sorted(
        {_nearest(pc, round(centre + spread[i % 4]), low, high) for i, pc in enumerate(chord.tones)}
    )
    return pitches


def _segments(bar: Bar) -> list[tuple[int, int]]:
    """Runs of beats (start index, end index) that share one chord."""
    out, start = [], 0
    for i in range(1, len(bar.beats) + 1):
        if i == len(bar.beats) or bar.chords[i] != bar.chords[start]:
            out.append((start, i))
            start = i
    return out


def _beat_end(bar: Bar, i: int) -> float:
    return bar.beats[i + 1] if i + 1 < len(bar.beats) else bar.end


def _span_end(bar: Bar, end_index: int) -> float:
    return bar.beats[end_index] if end_index < len(bar.beats) else bar.end


# --- parts ----------------------------------------------------------------------------------


def _piano(bars: list[Bar], level: int, rng: random.Random) -> list[Note]:
    notes: list[Note] = []
    voicing: list[int] | None = None
    for bar in bars:
        for s, e in _segments(bar):
            chord = bar.chords[s]
            voicing = _voicing(chord, voicing, 55, 79)
            start, end = bar.beats[s], _span_end(bar, e)
            bass = _nearest(chord.root, 43, 36, 50)
            notes.append(Note(start, (end - start) * 0.96, bass, 62 + 6 * level))
            if level == 0:
                for k, p in enumerate(voicing):
                    notes.append(Note(start + 0.012 * k, (end - start) * 0.94, p, 54))
                continue
            for i in range(s, e):
                b0, b1 = bar.beats[i], _beat_end(bar, i)
                div = 2 if level == 1 else 4
                order = voicing + voicing[-2:0:-1] if len(voicing) > 2 else voicing
                for k in range(div):
                    t = b0 + (b1 - b0) * k / div
                    p = order[((i - s) * div + k) % len(order)]
                    accent = 8 if k == 0 else 0
                    notes.append(
                        Note(t, (b1 - b0) / div * 1.6, p, 56 + accent + rng.randint(-4, 4))
                    )
                if level == 2 and i % 2 == 0:
                    top = _nearest(chord.tones[rng.randrange(len(chord.tones))], 84, 79, 91)
                    notes.append(Note(b0, (b1 - b0) * 1.8, top, 66))
                if level >= 1 and i == s + 2 and e - s >= 4:
                    notes.append(
                        Note(b0, (b1 - b0) * 1.9, _nearest(chord.root + 7, 48, 40, 55), 58)
                    )
    return notes


def _melody(
    bars: list[Bar], level: int, rng: random.Random, low: int, high: int, scale: tuple[int, ...]
) -> list[Note]:
    """A singing line: chord tones on strong beats, scale steps between, phrases with breaths."""
    notes: list[Note] = []
    centre = (low + high) // 2
    prev = centre
    allowed = [p for p in range(low, high + 1) if p % 12 in scale]

    def pick(chord: Chord, strong: bool) -> int:
        pool = [p for p in range(low, high + 1) if p % 12 in chord.tones] if strong else allowed
        near = [p for p in pool if abs(p - prev) <= (7 if strong else 3) and p != prev] or pool
        # Pull back toward the middle of the range so the line does not run off an end.
        weights = [1.0 / (1.0 + abs(p - prev)) + 0.4 / (1.0 + abs(p - centre)) for p in near]
        return rng.choices(near, weights)[0]

    for n, bar in enumerate(bars):
        phrase_pos = n % 4
        for s, e in _segments(bar):
            chord = bar.chords[s]
            if level == 0 or (level == 1 and phrase_pos == 3):
                # One long note per chord; the last bar of a phrase ends early (a breath).
                start, end = bar.beats[s], _span_end(bar, e)
                hold = 0.6 if phrase_pos == 3 else 0.97
                prev = pick(chord, True)
                notes.append(Note(start, (end - start) * hold, prev, 70 + rng.randint(-5, 5)))
                continue
            for i in range(s, e):
                b0, b1 = bar.beats[i], _beat_end(bar, i)
                strong = (i - s) % 2 == 0
                if level == 1:
                    if strong:
                        span = _beat_end(bar, min(i + 1, e - 1)) - b0 if i + 1 < e else b1 - b0
                        if rng.random() < 0.55 and i + 1 < e:
                            prev = pick(chord, True)
                            notes.append(Note(b0, span * 0.97, prev, 74 + rng.randint(-5, 5)))
                        else:
                            prev = pick(chord, True)
                            notes.append(Note(b0, (b1 - b0) * 0.97, prev, 74 + rng.randint(-5, 5)))
                            if i + 1 < e:
                                prev = pick(chord, False)
                                notes.append(
                                    Note(b1, (_beat_end(bar, i + 1) - b1) * 0.95, prev, 66)
                                )
                    continue
                if phrase_pos == 3 and i >= s + (e - s) // 2:
                    continue  # breath at the end of each four-bar phrase
                half = (b1 - b0) / 2
                prev = pick(chord, strong)
                notes.append(Note(b0, half * 0.96, prev, 76 + (6 if strong else 0)))
                if rng.random() < 0.8:
                    prev = pick(chord, False)
                    notes.append(Note(b0 + half, half * 0.96, prev, 68 + rng.randint(-4, 4)))
    # Level 1 writes pairs of beats at once; drop anything a longer note already covers.
    notes.sort(key=lambda x: x.start)
    out: list[Note] = []
    for note in notes:
        if out and note.start < out[-1].start + out[-1].duration - 0.02:
            continue
        out.append(note)
    return out


def _pad(bars: list[Bar], level: int, low: int, high: int, velocity: int) -> list[Note]:
    notes: list[Note] = []
    voicing: list[int] | None = None
    for bar in bars:
        for s, e in _segments(bar):
            chord = bar.chords[s]
            voicing = _voicing(chord, voicing, low, high)
            start, end = bar.beats[s], _span_end(bar, e)
            for p in voicing:
                notes.append(Note(start, (end - start) * 1.02, p, velocity))
            if level >= 1:
                notes.append(
                    Note(
                        start, (end - start) * 1.02, _nearest(chord.root, 43, 36, 48), velocity + 4
                    )
                )
            if level == 2:
                notes.append(
                    Note(
                        start,
                        (end - start) * 1.02,
                        _nearest(chord.tones[1], high + 8, high + 2, high + 14),
                        velocity - 6,
                    )
                )
    return notes


def _bass(bars: list[Bar], level: int, rng: random.Random, scale: tuple[int, ...]) -> list[Note]:
    notes: list[Note] = []
    flat = [(bar, i) for bar in bars for i in range(len(bar.beats))]
    for idx, (bar, i) in enumerate(flat):
        chord = bar.chords[i]
        root = _nearest(chord.root, 36, 28, 43)
        b0, b1 = bar.beats[i], _beat_end(bar, i)
        new_chord = i == 0 or bar.chords[i - 1] != chord
        if level == 0:
            if new_chord:
                seg_end = next(e for s, e in _segments(bar) if s <= i < e)
                notes.append(Note(b0, (_span_end(bar, seg_end) - b0) * 0.95, root, 84))
            continue
        nxt = flat[idx + 1][0].chords[flat[idx + 1][1]] if idx + 1 < len(flat) else chord
        if level == 1:
            if new_chord or i % 2 == 0:
                pitch = (
                    root if (new_chord or i == 0) else _nearest(chord.root + 7, root + 7, 28, 50)
                )
                notes.append(Note(b0, (b1 - b0) * 0.9, pitch, 88 if new_chord else 78))
            continue
        half = (b1 - b0) / 2
        notes.append(Note(b0, half * 0.9, root, 92 if new_chord else 82))
        if nxt != chord:  # approach the next root by a step
            target = _nearest(nxt.root, root, 28, 45)
            step = target - 1 if (target - 1) % 12 in scale else target + 1
            notes.append(Note(b0 + half, half * 0.9, step, 76))
        else:
            choice = rng.choice((root + 12, _nearest(chord.root + 7, root + 7, 28, 50), root))
            notes.append(Note(b0 + half, half * 0.9, choice, 74))
    return notes


def _guitar(bars: list[Bar], level: int, rng: random.Random) -> list[Note]:
    notes: list[Note] = []
    voicing: list[int] | None = None

    def strum(t: float, length: float, pitches: list[int], vel: int, up: bool) -> None:
        order = list(reversed(pitches)) if up else pitches
        for k, p in enumerate(order[: (3 if up else len(order))]):
            notes.append(Note(t + 0.014 * k, length, p, vel - 2 * k + rng.randint(-3, 3)))

    for bar in bars:
        for s, e in _segments(bar):
            chord = bar.chords[s]
            upper = _voicing(chord, voicing, 55, 76)
            voicing = upper
            full = [_nearest(chord.root, 45, 40, 52), *upper]
            if level == 0:
                start, end = bar.beats[s], _span_end(bar, e)
                strum(start, (end - start) * 0.95, full, 66, False)
                continue
            for i in range(s, e):
                b0, b1 = bar.beats[i], _beat_end(bar, i)
                half = (b1 - b0) / 2
                strum(b0, half * 1.7, full, 72 if (i - s) % 2 == 0 else 62, False)
                if level == 2 or (i - s) % 2 == 1:
                    strum(b0 + half, half * 0.9, full, 54, True)
    return notes


def _drums(bars: list[Bar], level: int, rng: random.Random) -> list[Note]:
    kick, snare, rim, hat, open_hat, crash = 36, 38, 37, 42, 46, 49
    toms = (50, 47, 45, 43)
    notes: list[Note] = []

    def hit(t: float, pitch: int, vel: int) -> None:
        notes.append(Note(t, 0.1, pitch, vel + rng.randint(-4, 4), DRUM_CHANNEL))

    for n, bar in enumerate(bars):
        count = len(bar.beats)
        fill = level == 2 and n % 8 == 7 and count >= 4
        if level >= 1 and n % 8 == 0 and n > 0:
            hit(bar.beats[0], crash, 84)
        for i in range(count):
            b0, b1 = bar.beats[i], _beat_end(bar, i)
            half = (b1 - b0) / 2
            backbeat = count % 2 == 0 and i % 2 == 1
            if fill and i == count - 1:
                for k in range(4):
                    hit(b0 + (b1 - b0) * k / 4, toms[k], 78 + 5 * k)
                continue
            if level == 0:
                if i == 0:
                    hit(b0, kick, 70)
                if backbeat or (count % 2 == 1 and i > 0):
                    hit(b0, rim, 52)
                hit(b0, hat, 44)
                continue
            if i == 0 or (count % 2 == 0 and i == count // 2):
                hit(b0, kick, 96)
            if backbeat or (count % 2 == 1 and i == count - 1):
                hit(b0, snare, 90)
            hit(b0, hat, 62)
            hit(b0 + half, open_hat if (level == 2 and i == count - 1 and not fill) else hat, 48)
            if level == 2 and i % 2 == 1 and rng.random() < 0.5:
                hit(b0 + half, kick, 74)
    return notes


def arrange(context: dict[str, Any], instrument: str, fidelity: float, seed: int) -> Arrangement:
    """Write one instrument's part for the recording described by `context`."""
    if instrument not in INSTRUMENTS:
        raise ArrangerError(f"Unknown instrument '{instrument}'")
    bars, info = build_bars(context)
    level = density_level(fidelity)
    rng = random.Random(seed)  # noqa: S311 - musical variation, not security
    scale = tuple(info["scale"])
    spec = INSTRUMENTS[instrument]
    programs = {0: int(spec["program"])}
    if instrument == "piano":
        notes = _piano(bars, level, rng)
    elif instrument in MELODIC:
        notes = _melody(bars, level, rng, int(spec["low"]), int(spec["high"]), scale)
    elif instrument == "strings":
        notes = _pad(bars, level, 55, 76, 62)
    elif instrument == "synth":
        notes = _pad(bars, level, 52, 72, 58)
    elif instrument == "bass":
        notes = _bass(bars, level, rng, scale)
    elif instrument == "guitar":
        notes = _guitar(bars, level, rng)
    else:
        notes = _drums(bars, level, rng)
        programs = {DRUM_CHANNEL: 0}

    duration = float(context["frames"]) / float(context["sample_rate"])
    jitter = 0.003 if instrument == "drums" else 0.008
    shaped: list[Note] = []
    for note in notes:
        start = max(0.0, note.start + rng.uniform(-jitter, jitter))
        length = min(note.duration, duration - start)
        if length > 0.02:
            shaped.append(Note(start, length, note.pitch, note.velocity, note.channel))
    if not shaped:
        raise ArrangerError("The arranger wrote no notes for this recording")
    info.update(
        {
            "instrument": instrument,
            "label": spec["label"],
            "density": ("sparse", "moving", "busy")[level],
            "note_count": len(shaped),
            "seed": seed,
        }
    )
    return Arrangement(shaped, programs, info)
