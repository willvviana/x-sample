"""Structured composition: a complete piece written as notes, one part per instrument.

This is the generalisation of the score that produced the first release ("Quiet Hours"): the
same form (introduction, theme, theme with a counter-melody, development, build, climax,
resolution, ending with a ritardando and a held final chord), the same accompaniment
patterns and the same way of shaping velocity, timing, pedal, expression and vibrato, but
for any key, tempo, length and choice of instruments, with the melodies written by rule
from a seed instead of by hand.

It is rule-based and deterministic for a seed. It is not a neural model and nothing here
listens: the result is a candidate for a person to hear.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from xsample.generation.midi import DRUM_CHANNEL, Control, Note

OFFSET = 0.30  # silence before the first note
STYLES = ("ballad", "pop", "jazz", "ambient")
KEY_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
MIN_SECONDS, MAX_SECONDS = 10.0, 600.0

# slug -> label, General MIDI program, level (LUFS), high-pass (Hz), pan and reverb send (0-127)
INSTRUMENTS: dict[str, dict[str, Any]] = {
    "piano": {"label": "Piano", "program": 0, "lufs": -20.0, "hp": 30, "pan": 60, "reverb": 48},
    "violin": {"label": "Violin", "program": 40, "lufs": -22.0, "hp": 170, "pan": 82, "reverb": 84},
    "cello": {"label": "Cello", "program": 42, "lufs": -23.0, "hp": 55, "pan": 50, "reverb": 72},
    "flute": {"label": "Flute", "program": 73, "lufs": -23.5, "hp": 200, "pan": 76, "reverb": 72},
    "strings": {"label": "Strings", "program": 48, "lufs": -26.0, "hp": 110, "pan": 70,
                "reverb": 80},
    "guitar": {"label": "Acoustic guitar", "program": 25, "lufs": -23.0, "hp": 70, "pan": 44,
               "reverb": 40},
    "synth": {"label": "Synth pad", "program": 89, "lufs": -27.0, "hp": 90, "pan": 64,
              "reverb": 60},
    "bass": {"label": "Bass", "program": 33, "lufs": -25.0, "hp": 28, "pan": 64, "reverb": 8},
    "drums": {"label": "Drums", "program": 0, "lufs": -25.0, "hp": 28, "pan": 64, "reverb": 34},
}  # fmt: skip
SUSTAINED = {"violin", "cello", "flute", "strings", "synth"}
OCTAVE = {"cello": -12, "guitar": -12}  # where an instrument plays a melodic line

# --- harmony --------------------------------------------------------------------------------
# quality -> intervals above the root that the accompaniment voices
QUALITY: dict[str, tuple[int, ...]] = {
    "m9": (3, 7, 10, 14), "m7": (3, 7, 10), "m": (0, 3, 7),
    "maj9": (4, 7, 11, 14), "maj7": (4, 7, 11), "add9": (0, 2, 4, 7), "M": (0, 4, 7),
    "7": (0, 4, 7, 10), "7sus": (0, 5, 7, 10), "7b9": (1, 4, 7, 10), "9": (2, 4, 7, 10),
    "sus": (0, 5, 7),
}  # fmt: skip
SCALES = {"minor": (0, 2, 3, 5, 7, 8, 10), "major": (0, 2, 4, 5, 7, 9, 11)}
_DOM: tuple[tuple[int, str], tuple[int, str]] = ((7, "7sus"), (7, "7"))
# Chords as (semitones above the tonic, quality); a pair shares one bar. The minor palettes
# are the first release's progressions in scale degrees.
PALETTES: dict[str, dict[str, list[Any]]] = {
    "minor": {
        "theme": [(0, "m9"), (8, "maj9"), (5, "m9"), _DOM,
                  (0, "m9"), (8, "maj9"), ((5, "m7"), (10, "9")), _DOM],
        "development": [(8, "maj9"), (10, "add9"), (7, "m7"), (0, "m7"),
                        (5, "m9"), (10, "9"), (3, "maj7"), (7, "7b9")],
        "build": [(5, "m7"), (7, "m7"), (8, "maj9"), _DOM],
        "peak": [(0, "m"), (8, "M"), (3, "M"), (10, "M"),
                 (0, "m"), (8, "M"), ((5, "m7"), (10, "9")), _DOM],
        "bridge": [(3, "maj7"), (10, "add9"), (5, "m9"), (0, "m7"),
                   (8, "maj9"), (3, "maj7"), (5, "m7"), _DOM],
    },
    "major": {
        "theme": [(0, "add9"), (9, "m7"), (5, "maj9"), ((7, "sus"), (7, "M")),
                  (0, "add9"), (9, "m7"), ((2, "m7"), (5, "maj7")), _DOM],
        "development": [(5, "maj9"), (7, "M"), (4, "m7"), (9, "m7"),
                        (2, "m9"), (7, "9"), (0, "maj7"), _DOM],
        "build": [(2, "m7"), (4, "m7"), (5, "maj9"), _DOM],
        "peak": [(0, "M"), (7, "M"), (9, "m"), (5, "M"),
                 (0, "M"), (7, "M"), ((2, "m7"), (5, "M")), _DOM],
        "bridge": [(9, "m7"), (5, "maj9"), (0, "add9"), (7, "M"),
                   (9, "m7"), (5, "maj9"), (2, "m7"), _DOM],
    },
}  # fmt: skip

# --- form -----------------------------------------------------------------------------------
NAMES = {
    "intro": "Introduction", "theme": "Main theme", "counter": "Main theme with counter-melody",
    "development": "Development", "build": "Build", "peak": "Climax", "resolution": "Resolution",
    "outro": "Ending", "bridge": "Bridge", "variation": "Variation", "interlude": "Interlude",
}  # fmt: skip
# four-bar units -> (role, units); 13 units is the form of the first release
FORMS: dict[int, str] = {
    2: "T2", 3: "I1 T2", 4: "I1 T2 O1", 5: "I1 T2 R1 O1", 6: "I1 T2 P2 O1",
    7: "I1 T2 B1 P2 O1", 8: "I1 T2 D1 B1 P2 O1", 9: "I1 T2 D2 B1 P2 O1",
    10: "I1 T2 D2 B1 P2 R1 O1", 11: "I1 T2 C2 D2 B1 P2 O1", 12: "I1 T2 C2 D2 B1 P2 R1 O1",
    13: "I1 T2 C2 D2 B1 P2 R2 O1",
}  # fmt: skip
_ROLE = {"I": "intro", "T": "theme", "C": "counter", "D": "development", "B": "build",
         "P": "peak", "R": "resolution", "O": "outro"}  # fmt: skip
_EXTRAS = (("bridge", 2), ("variation", 2), ("climax", 3), ("development", 2), ("counter", 2),
           ("climax", 3))  # fmt: skip

# rhythm of one bar: (beat, length in beats)
RH: dict[str, list[tuple[float, float]]] = {
    "a": [(1, 1.5), (2.5, 0.5), (3, 1), (4, 1)], "b": [(1, 2), (3, 1), (4, 1)],
    "c": [(1, 1), (2, 1), (3, 1.5), (4.5, 0.5)], "d": [(1, 1), (2, 1), (3, 1), (4, 1)],
    "e": [(1, 2), (3, 2)], "f": [(1, 3), (4, 1)], "g": [(1, 4)],
    "h": [(1, 1.5), (2.5, 0.5), (3, 1.5), (4.5, 0.5)], "i": [(1, 1), (2, 1), (3, 2)],
}  # fmt: skip

KICK, STICK, SNARE, HAT, PEDAL_HAT, OPEN_HAT, CRASH, RIDE = 36, 37, 38, 42, 44, 46, 49, 51
TOM_HIGH, TOM_MID, TOM_LOW = 48, 45, 41

Line = list[tuple[int, float, float, int]]  # (bar from 0, beat, length in beats, pitch)


class CompositionError(Exception):
    """The request cannot be composed (no instrument, unknown style, ...)."""


@dataclass(frozen=True)
class Spec:
    title: str
    style: str
    bpm: float
    tonic: int  # pitch class, 0 = C
    mode: str  # "minor" or "major"
    duration_s: float
    instruments: tuple[str, ...]
    seed: int
    # Per instrument: which version of its part to write (0 = the original). A part's lines,
    # patterns and timing depend only on the seed, the piece and its own variation, so one
    # instrument can be rewritten while every other part stays note for note the same.
    variations: tuple[tuple[str, int], ...] = ()
    # (chords, theme, second) fixed by an earlier version of the piece, so that adding or
    # replacing an instrument does not hand the melody to another one.
    roles: tuple[str | None, str | None, str | None] | None = None
    # "auto": the instrumental forms (FORMS, four-bar units). "song": introduction, verse,
    # chorus and ending in two-bar steps (SONG_FORMS), so that a slow vocal piece of under a
    # minute still has a verse and a chorus (at 76 bpm FORMS gives it a verse only).
    form: str = "auto"

    def variation(self, slug: str | None) -> int:
        return dict(self.variations).get(slug or "", 0)

    def check(self) -> None:
        if self.style not in STYLES:
            raise CompositionError(f"Unknown style '{self.style}'")
        if self.mode not in SCALES or not 0 <= self.tonic <= 11:
            raise CompositionError("Unknown key")
        if not 40.0 <= self.bpm <= 200.0:
            raise CompositionError("The tempo must be between 40 and 200 bpm")
        if not MIN_SECONDS <= self.duration_s <= MAX_SECONDS:
            raise CompositionError("The length must be between 10 seconds and 10 minutes")
        unknown = [i for i in self.instruments if i not in INSTRUMENTS]
        if unknown or not self.instruments or len(set(self.instruments)) != len(self.instruments):
            raise CompositionError("Choose instruments from: " + ", ".join(INSTRUMENTS))
        if self.form not in ("auto", "song"):
            raise CompositionError(f"Unknown form '{self.form}'")
        if self.roles is not None and any(
            r is not None and r not in self.instruments for r in self.roles
        ):
            raise CompositionError("A fixed role names an instrument that is not in the piece")


@dataclass(frozen=True)
class Section:
    role: str
    name: str
    first: int  # 1-based bar
    bars: int
    harmony: list[Any]
    texture: str  # the role whose accompaniment is used
    half: int  # 4-bar sections: which half of an 8-bar idea (0 or 1)


@dataclass
class Part:
    clock: Clock
    seed: int
    channel: int = 0
    swing8: float = 0.0  # how late (in beats) an off-beat eighth is played
    notes: list[Note] = field(default_factory=list)
    controls: list[Control] = field(default_factory=list)
    # The written score, before any timing or velocity variation: [beat, beats, pitch,
    # velocity], beat 0 = bar 1. The performance layer (performance.py, ADR-0032) plays from it.
    score: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)  # noqa: S311 - musical variation, not security

    def add(self, ab: float, beats: float, pitch: int, velocity: float, jitter: float = 0.008,
            overlap: float = -0.01, late: float = 0.0) -> None:  # fmt: skip
        self.score.append([round(ab, 4), round(beats, 4), max(0, min(127, pitch)),
                           round(max(1.0, min(127.0, velocity)), 1)])  # fmt: skip
        if abs(ab * 2 - round(ab * 2)) < 1e-6 and round(ab * 2) % 2 == 1:
            late += self.swing8 * self.clock.beat
        start = max(0.0, self.clock.tm(ab) + late + self.rng.uniform(-jitter, jitter))
        duration = max(0.07, self.clock.tm(ab + beats) - start + overlap)
        vel = round(max(1, min(127, velocity + self.rng.uniform(-3.5, 3.5))))
        self.notes.append(Note(start, duration, max(0, min(127, pitch)), vel, self.channel))

    def cc(self, time: float, controller: int, value: float) -> None:
        self.controls.append(
            Control(max(0.0, time), controller, round(max(0, min(127, value))), self.channel)
        )

    def sing(self, ab: float, beats: float, pitch: int, velocity: float, fade: bool = False,
             jitter: float = 0.006) -> None:  # fmt: skip
        """A note on a sustained instrument: long notes swell and relax, vibrato comes in late."""
        self.add(ab, beats, pitch, velocity, jitter=jitter, overlap=0.035)
        start, end = self.clock.tm(ab), self.clock.tm(ab + beats)
        seconds = end - start
        if seconds > 1.1:
            steps = max(4, int(seconds / 0.12))
            for i in range(steps + 1):
                x = i / steps
                swell = 78 + 44 * (x / 0.55 if x < 0.55 else 1 - 0.45 * (x - 0.55) / 0.45)
                if fade:
                    swell = 96 * (1 - x) ** 1.5 + 6
                self.cc(start + x * seconds, 11, swell)
        else:
            self.cc(start - 0.005, 11, 108)
        self.cc(start - 0.005, 1, 0)
        if seconds > 0.6:
            for i in range(1, 5):
                self.cc(start + 0.25 + i * 0.08, 1, min(70, 16 * i + (10 if velocity > 90 else 0)))


class Clock:
    """Bars to seconds; the last three bars slow down and the final chord's bar is longest."""

    def __init__(self, bpm: float, bars: int, ritardando: bool) -> None:
        self.beat = 60.0 / bpm
        stretch = {bars - 2: 1.03, bars - 1: 1.10, bars: 1.24, bars + 1: 1.35} if ritardando else {}
        self.seconds = [4 * self.beat * stretch.get(bar, 1.0) for bar in range(1, bars + 6)]
        self.starts = [sum(self.seconds[:i]) for i in range(len(self.seconds))]

    def tm(self, ab: float) -> float:
        """Seconds at an absolute beat position (0 = bar 1, beat 1; four beats per bar)."""
        bar = max(0, min(int(ab // 4), len(self.seconds) - 1))
        return OFFSET + self.starts[bar] + (ab - 4 * bar) / 4 * self.seconds[bar]


def at(bar: int, beat: float = 1.0) -> float:
    """Absolute beat position of a 1-based bar and beat."""
    return (bar - 1) * 4 + (beat - 1)


def tail_seconds(duration_s: float) -> float:
    return 7.5 if duration_s >= 60 else 4.5 if duration_s >= 25 else 2.5


def bar_count(spec: Spec) -> int:
    """Whole bars before the final chord that bring the piece closest to the asked length."""
    bar = 240.0 / spec.bpm
    free = spec.duration_s - OFFSET - tail_seconds(spec.duration_s)
    bars = max(2, round(free / bar))
    if bars < 8:
        return bars
    return 4 * max(2, round((free - 0.37 * bar) / bar / 4))  # 0.37 bars: the ritardando


# (intro, verse, chorus, ending) bars, in the order they are preferred when equally close to
# the asked length: verse and chorus of the same size first, then the longer introduction
# (Phase 4B: over a two-bar introduction ACE-Step began the verse inside it in most takes).
SONG_FORMS: tuple[tuple[int, int, int, int], ...] = (
    (4, 8, 8, 4),
    (4, 8, 8, 2),
    (2, 8, 8, 4),
    (2, 8, 8, 2),
    (4, 4, 8, 2),
    (4, 4, 4, 4),
    (4, 4, 4, 2),
    (2, 4, 4, 4),
    (2, 4, 4, 2),
)


def song_layout(spec: Spec) -> list[tuple[str, int]]:
    """The song form whose length (with the ritardando and the final chord) is closest to the
    asked one."""
    bar = 240.0 / spec.bpm
    free = spec.duration_s - OFFSET - tail_seconds(spec.duration_s) - 0.37 * bar
    best = min(SONG_FORMS, key=lambda f: abs(sum(f) * bar - free))
    intro, verse, chorus, ending = best
    return [("intro", intro), ("theme", verse), ("peak", chorus), ("outro", ending)]


def plan(spec: Spec) -> list[Section]:
    bars = bar_count(spec)
    if spec.form == "song":
        layout: list[tuple[str, int]] = song_layout(spec)
    elif bars < 8:
        layout = [("theme", bars)]
    else:
        units = bars // 4
        text = FORMS[min(units, 13)].split()
        layout = [(_ROLE[t[0]], 4 * int(t[1:])) for t in text]
        extras: list[tuple[str, int]] = []
        left, i = units - 13, 0
        while left > 0:
            role, size = _EXTRAS[i % len(_EXTRAS)]
            i += 1
            if size > left:
                extras.append(("interlude", 4) if left == 1 else ("variation", 8))
                break
            left -= size
            extras += [("build", 4), ("peak", 8)] if role == "climax" else [(role, 4 * size)]
        if extras:
            cut = next(k for k, (role, _) in enumerate(layout) if role == "resolution")
            layout[cut:cut] = extras
    palette = PALETTES[spec.mode]
    has_body = any(role in ("counter", "development", "peak") for role, _ in layout)
    sections: list[Section] = []
    seen: dict[str, int] = {}
    first = 1
    for role, n in layout:
        seen[role] = seen.get(role, 0) + 1
        half = 0
        if role in ("intro", "outro"):
            harmony = palette["theme"][:4]
        elif role == "interlude":
            harmony, half = palette["theme"][4:], 1
        elif role in ("theme", "counter", "resolution", "variation"):
            harmony = palette["theme"][:n]
        else:
            harmony = palette[role][:n]
        harmony = list(harmony[:n])
        texture = role
        if role == "theme" and not has_body:
            texture = "counter"  # a short piece has one body section: give it the full band
        name = NAMES[role] + (f" {seen[role]}" if seen[role] > 1 else "")
        sections.append(Section(role, name, first, n, harmony, texture, half))
        first += n
    last = sections[-1]
    last.harmony[-1] = _DOM  # the last bar always leads into the final chord
    return sections


def segments(section: Section) -> list[tuple[tuple[int, str], float, float, int]]:
    """(chord, absolute beat, beats, bar index in the section) for every chord of a section."""
    out = []
    for i, entry in enumerate(section.harmony):
        ab = at(section.first + i)
        if isinstance(entry[0], tuple):
            out += [(entry[0], ab, 2.0, i), (entry[1], ab + 2, 2.0, i)]
        else:
            out.append((entry, ab, 4.0, i))
    return out


def chord_at(entry: Any, beat: float) -> tuple[int, str]:
    if isinstance(entry[0], tuple):
        chord: tuple[int, str] = entry[0] if beat < 3 else entry[1]
        return chord
    single: tuple[int, str] = entry
    return single


def low_root(tonic: int, chord: tuple[int, str]) -> int:
    """The chord's root between G1 and F#2 (the register of the piano's left hand and the bass)."""
    return 31 + ((tonic + chord[0] - 7) % 12)


def voicing(tonic: int, chord: tuple[int, str]) -> list[int]:
    """Four notes around middle C: every chord lies in the same octave, so voices move little."""
    root = tonic + chord[0]
    pitches = sorted({53 + ((root + i - 53) % 12) for i in QUALITY[chord[1]]})
    while len(pitches) < 4:
        pitches.append(pitches[len(pitches) - 3] + 12)
    return sorted(pitches)[:4]


def melody_tones(tonic: int, chord: tuple[int, str]) -> set[int]:
    root = tonic + chord[0]
    return {root % 12} | {(root + i) % 12 for i in QUALITY[chord[1]] if i != 1}


def third(quality: str) -> int:
    if "sus" in quality:
        return 5
    return 3 if quality.startswith("m") and not quality.startswith("maj") else 4


def write_line(rng: random.Random, spec: Spec, harmony: list[Any], rhythms: list[str],
               targets: list[int], lo: int, hi: int) -> Line:  # fmt: skip
    """A melodic line: chord tones on beats 1 and 3 near the bar's target pitch, joined by
    passing and neighbour notes of the scale."""
    events = [(bar, beat, length) for bar, name in enumerate(rhythms[: len(harmony)])
              for beat, length in RH[name]]  # fmt: skip
    pitch: list[int | None] = [None] * len(events)
    previous: int | None = None
    for i, (bar, beat, _length) in enumerate(events):
        if beat not in (1, 3):
            continue
        tones = melody_tones(spec.tonic, chord_at(harmony[bar], beat))
        following = targets[min(bar + 1, len(targets) - 1)]
        goal = targets[bar] + (0.0 if beat == 1 else 0.4 * (following - targets[bar]))

        def cost(p: int, goal: float = goal, previous: int | None = previous) -> float:
            value = abs(p - goal) + rng.uniform(0, 1.3)
            if previous is not None:
                value += 2.5 if p == previous else 1.5 * max(0, abs(p - previous) - 7)
            return value

        previous = min((p for p in range(lo, hi + 1) if p % 12 in tones), key=cost)
        pitch[i] = previous
    lead = (spec.tonic + 11) % 12
    for i, (bar, beat, _length) in enumerate(events):
        if pitch[i] is not None:
            continue
        before = pitch[i - 1]
        assert before is not None
        after = next((p for p in pitch[i + 1 :] if p is not None), before)
        pcs = {(spec.tonic + s) % 12 for s in SCALES[spec.mode]}
        if lead in melody_tones(spec.tonic, chord_at(harmony[bar], beat)):
            pcs = (pcs - {(spec.tonic + 10) % 12}) | {lead}  # the dominant raises the seventh
        scale = [p for p in range(lo - 3, hi + 4) if p % 12 in pcs]
        between = [p for p in scale if min(before, after) < p < max(before, after)]
        if between:
            middle = (before + after) / 2
            pitch[i] = min(between, key=lambda p: abs(p - middle))
        else:
            below = max((p for p in scale if p < before), default=before)
            above = min((p for p in scale if p > before), default=before)
            choices = [p for p in (below, above) if p != after] or [below]
            pitch[i] = rng.choice(choices)
    return [(bar, beat, length, p) for (bar, beat, length), p in zip(events, pitch, strict=True)
            if p is not None]  # fmt: skip


class Composer:
    def __init__(self, spec: Spec) -> None:
        spec.check()
        self.spec = spec
        self.sections = plan(spec)
        self.bars = sum(s.bars for s in self.sections)
        self.clock = Clock(spec.bpm, self.bars, ritardando=self.bars >= 8)
        self.tail = tail_seconds(spec.duration_s)
        self.final = at(self.bars + 1)
        self.end = self.clock.tm(self.final) + self.tail
        self.top = 67 + ((spec.tonic - 7) % 12)  # the tonic between G4 and F#5
        chosen = spec.instruments

        def pick(order: tuple[str, ...]) -> str | None:
            return next((i for i in order if i in chosen), None)

        self.chords = pick(("piano", "guitar", "synth", "strings"))
        self.theme = pick(("piano", "guitar", "flute", "violin", "cello", "synth", "strings"))
        pad_chords = self.chords in ("synth", "strings")
        self.second: str | None = next(
            (i for i in ("violin", "flute", "cello", "strings", "guitar")
             if i in chosen and i != self.theme and not (pad_chords and i == self.chords)),
            None,
        )  # fmt: skip
        if spec.roles is not None:
            fixed = dict(zip(("chords", "theme", "second"), spec.roles, strict=True))
            self.chords = fixed["chords"] if fixed["chords"] is not None else self.chords
            self.theme = fixed["theme"] if fixed["theme"] is not None else self.theme
            if fixed["second"] is not None:
                self.second = fixed["second"]
            elif self.second in (self.theme, self.chords):
                self.second = None
        self.swing8 = 0.14 if spec.style == "jazz" else 0.0
        self.parts: dict[str, Part] = {}
        for index, slug in enumerate(chosen):
            v = spec.variation(slug)
            seed = spec.seed * 100 + index + 1 + 7919 * v
            part = Part(self.clock, seed, DRUM_CHANNEL if slug == "drums" else 0, self.swing8)
            info = INSTRUMENTS[slug]
            for controller, value in ((7, 100), (10, info["pan"]), (91, info["reverb"]),
                                      (93, 0), (11, 127)):  # fmt: skip
                part.cc(0.0, controller, value)
            self.parts[slug] = part
        self._write_material()

    def _hold(self, beats: float) -> float:
        """Beats a note of the final chord may last so that it ends before the piece does."""
        return min(beats, (self.tail - 0.5) / (self.clock.seconds[self.bars] / 4))

    # --- melodic material ---------------------------------------------------------------------
    def _rng(self, name: str) -> random.Random:
        """The random source of one melodic line; a new version of the instrument that plays
        the line gets a new line."""
        owner = {"theme": self.theme, "variation": self.theme, "outro": self.theme,
                 "counter": self.second, "entry": self.second, "build": self.second,
                 "calm": self.second}.get(name, self.second or self.theme)  # fmt: skip
        v = self.spec.variation(owner)
        key = f"{self.spec.seed}:{name}" if v == 0 else f"{self.spec.seed}:{name}:v{v}"
        return random.Random(key)  # noqa: S311 - musical variation

    def _var(self, slug: str) -> int:
        return self.spec.variation(slug)

    def _motif(self, rng: random.Random, n: int) -> tuple[list[str], list[int]]:
        """Rhythms and contour of the theme, drawn from `rng`."""
        first = rng.choice("ach")
        rhythms = [first, rng.choice("bfi"), first, rng.choice("be"),
                   rng.choice("hc" + first), rng.choice("cda"), rng.choice("dia"), "e"]  # fmt: skip
        shape = [3, 0, -4, -5, 5, 1, -2, 0]
        for bar in (1, 2, 5, 6):
            shape[bar] += rng.choice((-2, 0, 0, 2))
        if n < 8:
            rhythms, shape = [*rhythms[: n - 1], "e"], [*shape[: n - 1], 0]
        return rhythms, shape

    def _write_material(self) -> None:
        spec, top = self.spec, self.top
        palette = PALETTES[spec.mode]
        body = next(s for s in self.sections if s.role == "theme")
        n = max(body.bars, 8) if body.bars >= 8 else body.bars
        harmony = body.harmony if body.bars < 8 else palette["theme"]
        # The climax line follows the original theme's rhythm, whoever plays the theme now,
        # so a new version of the theme instrument leaves the climax instrument unchanged.
        original = random.Random(f"{spec.seed}:theme")  # noqa: S311 - musical variation
        base_rhythms, base_shape = self._motif(original, n)
        if spec.variation(self.theme) == 0:
            rng, rhythms, shape = original, base_rhythms, base_shape
        else:
            rng = self._rng("theme")
            rhythms, shape = self._motif(rng, n)
        self.theme_rhythms, self.theme_shape = rhythms, shape
        targets = [top + s for s in shape]
        self.line_theme = write_line(rng, spec, harmony, rhythms, targets, top - 8, top + 10)
        varied = list(rhythms)
        if n == 8:
            varied[1], varied[5] = rng.choice("ad"), rng.choice("hi")
        self.line_variation = write_line(self._rng("variation"), spec, harmony, varied, targets,
                                         top - 8, top + 10)  # fmt: skip
        peak_targets = [top + 12 + b for b in base_shape]
        self.line_peak = write_line(self._rng("peak"), spec, palette["peak"], base_rhythms,
                                    peak_targets, top + 4, top + 22)  # fmt: skip

        def up(rel: list[int]) -> list[int]:
            return [top + r for r in rel]

        self.line_counter = write_line(
            self._rng("counter"), spec, harmony, list("fefeiaii")[:n],
            up([-5, 1, -1, -6, 1, 2, 5, 6])[:n], top - 12, top + 12)  # fmt: skip
        self.line_entry = write_line(self._rng("entry"), spec, palette["theme"][4:], list("ggee"),
                                     up([0, 0, 1, -1]), top - 7, top + 7)  # fmt: skip
        self.line_development = write_line(
            self._rng("development"), spec, palette["development"], list("iabfaibd"),
            up([5, 7, 8, 3, 8, 5, 7, 3]), top - 2, top + 12)  # fmt: skip
        self.line_build = write_line(self._rng("build"), spec, palette["build"], list("ggee"),
                                     up([0, 2, 4, 8]), top - 3, top + 14)  # fmt: skip
        self.line_bridge = write_line(
            self._rng("bridge"), spec, palette["bridge"], list("fbfebife"),
            up([-2, 0, -4, -5, 1, 0, -2, -1]), top - 10, top + 5)  # fmt: skip
        self.line_calm = write_line(self._rng("calm"), spec, palette["theme"][4:], list("ggeg"),
                                    up([3, 0, 1, 2]), top - 5, top + 8)  # fmt: skip
        self.line_outro = write_line(self._rng("outro"), spec, palette["theme"][:4], list("geee"),
                                     up([0, 3, -4, 0]), top - 8, top + 7)  # fmt: skip

    # --- voices -------------------------------------------------------------------------------
    def _play(self, slug: str, section: Section, line: Line, velocity: float,
              offset: int = 0, crescendo: float = 0.0, shift: int = 0) -> None:  # fmt: skip
        """Put a line (bars counted from `offset` inside the section) on an instrument."""
        part = self.parts[slug]
        octave = OCTAVE.get(slug, 0) + shift
        for bar, beat, length, pitch in line:
            if bar + offset >= section.bars:
                continue
            ab = at(section.first + offset + bar, beat)
            vel = velocity + crescendo * bar
            if slug in SUSTAINED:
                part.sing(ab, length, pitch + octave, vel)
            else:
                part.add(ab, length, pitch + octave, vel + (4 if beat == 1 else 0), overlap=0.02)

    def _melodies(self) -> None:
        theme, second = self.theme, self.second
        lead = second or theme  # who carries a line the piece cannot do without
        for index, s in enumerate(self.sections):
            nxt = self.sections[index + 1] if index + 1 < len(self.sections) else None
            role = s.role
            if self.spec.form == "song" and role in ("intro", "theme", "peak"):
                self._song_section(s)
                continue
            if theme is not None:
                if role in ("theme", "counter", "resolution"):
                    velocity = {"theme": 86.0, "counter": 88.0, "resolution": 80.0}[role]
                    self._play(theme, s, self.line_theme, velocity)
                elif role == "variation":
                    self._play(theme, s, self.line_variation, 86)
                elif role == "outro":
                    self._play(theme, s, self.line_outro, 74, crescendo=-3)
                elif role == "intro" and nxt is not None and nxt.role == "theme":
                    self._pickup(theme, s)
            if second is not None:
                if role == "theme" and s.bars == 8 and s.texture == "theme":
                    self._play(second, s, self.line_entry, 62, offset=4)
                elif role in ("counter", "variation") or s.texture == "counter":
                    self._play(second, s, self.line_counter, 74 if role != "variation" else 76)
                elif role == "build":
                    self._play(second, s, self.line_build, 82, crescendo=5)
                elif role == "resolution":
                    self._play(second, s, [e for e in self.line_counter if e[0] < 4], 68)
                    self._play(second, s, self.line_calm, 64, offset=4)
                elif role == "outro" and nxt is None:
                    part = self.parts[second]
                    pitch = self.top - 5 + OCTAVE.get(second, 0)
                    hold = at(s.first + s.bars - 2)
                    part.sing(hold, self.final - hold + self._hold(5.0), pitch, 58, fade=True)
            if lead is not None:
                shift = 0 if lead in SUSTAINED or lead == "piano" else -12
                if role == "development":
                    line = [e for e in self.line_development if e[0] >= 4 * s.half]
                    self._play(lead, s, line, 86, offset=-4 * s.half)
                elif role == "peak":
                    self._play(lead, s, self.line_peak, 98, shift=shift)
                elif role == "bridge":
                    self._play(lead, s, self.line_bridge, 78)
        flute = "flute" in self.parts and "flute" not in (theme, second)
        if flute:  # a spare flute doubles the climax
            peaks = [s for s in self.sections if s.role == "peak"]
            for s in peaks:
                self._play("flute", s, self.line_peak, 84)
            # A piece without a climax (short pieces): it doubles the theme's last statement,
            # so an added flute is never silent. Pieces with a climax are unchanged.
            last = [s for s in self.sections if s.role in ("theme", "counter", "variation")]
            if not peaks and last:
                s = last[-1]
                line = self.line_variation if s.role == "variation" else self.line_theme
                self._play("flute", s, line, 74)

    def _song_section(self, s: Section) -> None:
        """Song form: the verse and the chorus leave the melody to the singer. Two melodies at
        once (the composer's theme and the voice) do not fit, so the theme is heard in the
        introduction and the ending only; under the voice the second instrument holds soft
        chord tones (one per bar, moving as little as possible) below the voice's register."""
        if s.role == "intro":
            if self.theme is not None:
                self._play(self.theme, s, self.line_theme, 74)
            return
        if self.second is None:
            return
        part = self.parts[self.second]
        low, high = self.top - 12 + OCTAVE.get(self.second, 0), self.top - 4
        previous = (low + high) // 2
        velocity = 54.0 if s.role == "theme" else 62.0
        for i, entry in enumerate(s.harmony):
            tones = melody_tones(self.spec.tonic, chord_at(entry, 1))
            choices = [p for p in range(low, high + 1) if p % 12 in tones] or [previous]
            pitch = min(choices, key=lambda p: (abs(p - previous), p))
            ab = at(s.first + i)
            if self.second in SUSTAINED:
                part.sing(ab, 4.0, pitch, velocity)
            else:
                part.add(ab, 4.0, pitch, velocity)
            previous = pitch

    def _pickup(self, slug: str, section: Section) -> None:
        """Two notes at the end of the introduction that lead into the theme's first note."""
        first = self.line_theme[0][3] + OCTAVE.get(slug, 0)
        pcs = {(self.spec.tonic + s) % 12 for s in SCALES[self.spec.mode]}
        tones = melody_tones(self.spec.tonic, chord_at(section.harmony[-1], 4))
        below = [p for p in range(first - 7, first) if p % 12 in (pcs | tones)]
        if len(below) < 2:
            return
        last = section.first + section.bars - 1
        part = self.parts[slug]
        part.add(at(last, 3), 1, below[-2], 66)
        part.add(at(last, 4), 1, below[-1], 70)

    # --- accompaniment ------------------------------------------------------------------------
    def _keys(self, slug: str) -> None:
        """Piano or guitar accompaniment: the patterns of the first release."""
        part, tonic, style = self.parts[slug], self.spec.tonic, self.spec.style
        piano = slug == "piano"
        lift = 0 if piano else 12  # a guitar has no notes below E2
        level = {"intro": 60, "theme": 66, "counter": 68, "development": 66, "build": 68,
                 "peak": 86, "resolution": 62, "outro": 56, "bridge": 62, "variation": 68,
                 "interlude": 58}  # fmt: skip
        pattern = {"intro": "arp", "outro": "arp", "interlude": "arp", "development": "broken",
                   "bridge": "broken", "build": "build", "peak": "peak"}  # fmt: skip
        alt = (
            None,
            {"ballad": "broken", "broken": "ballad"},
            {"ballad": "arp", "broken": "ballad", "arp": "broken"},
        )[self._var(slug) % 3]
        for s in self.sections:
            kind = pattern.get(s.texture, "ballad")
            if alt is not None and s.texture not in ("build", "peak"):
                kind = alt.get(kind, kind)
            if style == "ambient":
                kind = {"ballad": "broken", "peak": "broken", "build": "arp"}.get(kind, kind)
            elif style == "jazz" and kind == "ballad":
                kind = "comp"
            for chord, ab, beats, bar in segments(s):
                r, v = low_root(tonic, chord) + lift, voicing(tonic, chord)
                vel = float(level[s.texture]) - (4 if s.role == "resolution" and bar >= 4 else 0)
                if piano:  # sustain pedal: changed with every chord
                    part.cc(self.clock.tm(ab) - 0.03, 64, 0)
                    part.cc(self.clock.tm(ab) + 0.07, 64, 127)
                if kind == "arp":
                    order = [r, r + 7, v[0], v[1], v[2], v[3], v[2], v[1]]
                    if beats == 2:
                        order = [r, v[1], v[2], v[3]]
                    if s.role == "outro":
                        vel -= 3.0 * bar  # fading with the ritardando
                    for i, pitch in enumerate(order):
                        shape = -5 if i < 2 else 3 - abs(i - 5) * 1.5
                        part.add(ab + i * 0.5, beats - i * 0.5, pitch, vel + shape)
                elif kind in ("ballad", "comp"):
                    part.add(ab, beats, r, vel + 2)
                    part.add(ab, beats, r + 7, vel - 4, late=0.012)
                    hits = [(0.0, 1.5, 0.0), (1.5, 1.5, -5.0), (3.0, 1.0, -8.0)]
                    if kind == "comp":
                        hits = [(0.5, 1.0, -2.0), (2.5, 1.0, -5.0)]
                    if beats == 2:
                        hits = [(0.0, 1.5, 0.0), (1.5, 0.5, -6.0)]
                    else:
                        part.add(ab + 2, 2, r + 7, vel - 8)
                    for offset, length, delta in hits:
                        for k, pitch in enumerate(v):
                            part.add(ab + offset, length, pitch, vel - 6 + delta, late=0.009 * k)
                elif kind == "broken":
                    part.add(ab, 2, r, vel + 2)
                    if beats == 4:
                        part.add(ab + 2, 2, r + 12, vel - 4)
                    for i, k in enumerate([0, 1, 2, 1, 3, 1, 2, 1][: int(beats * 2)]):
                        part.add(ab + i * 0.5, 1.0, v[k], vel - 4 + (3 if i % 4 == 0 else 0))
                elif kind == "build":
                    progress = (ab - at(s.first)) / (4 * s.bars)
                    for beat in range(int(beats)):
                        grow = vel + 20 * (progress + beat / 16)
                        if beat % 2 == 0:
                            part.add(ab + beat, 2, r, grow)
                            part.add(ab + beat, 2, r + 12, grow - 4)
                        for k, pitch in enumerate(v):
                            part.add(ab + beat, 1.0, pitch, grow - 6, late=0.006 * k)
                else:  # peak
                    hits = [(0.0, 1.5, 0.0), (1.5, 1.5, -6.0), (3.0, 1.0, -3.0)]
                    if beats == 2:
                        hits = [(0.0, 1.5, 0.0), (1.5, 0.5, -6.0)]
                    wide = [*v, v[0] + 12, v[1] + 12] if piano else v
                    for offset, length, delta in hits:
                        part.add(ab + offset, length, r, vel + delta)
                        part.add(ab + offset, length, r + 12, vel + delta - 3)
                        for k, pitch in enumerate(wide):
                            part.add(ab + offset, length, pitch, vel + delta - 8, late=0.005 * k)
        # final chord, rolled upwards and held
        final = self.final
        hold = self._hold(7.0)
        colour = 15 if self.spec.mode == "minor" else 16
        root = low_root(tonic, (0, "m")) + lift
        if root < 36 + lift:
            root += 12
        rolled = [root + i for i in (0, 7, 12, colour, 19, 26, 31, 36)]
        if piano:
            part.cc(self.clock.tm(final) - 0.03, 64, 0)
            part.cc(self.clock.tm(final) + 0.07, 64, 127)
            part.cc(self.clock.tm(final) + self.tail - 0.6, 64, 0)
        for k, pitch in enumerate(rolled if piano else rolled[:6]):
            part.add(final, hold, pitch, 58 + (6 if k == len(rolled) - 1 else 0),
                     jitter=0.0, late=0.055 * k)  # fmt: skip

    def _pad(self, slug: str, lead: bool) -> None:
        """Held chords on strings or a synthesizer; quiet under a theme, full at the climax."""
        part, tonic = self.parts[slug], self.spec.tonic
        spread = self._var(slug) % 2 == 1  # another version: the voicing opened up
        level = {"counter": 46, "development": 52, "build": 56, "peak": 78, "resolution": 46,
                 "bridge": 52, "variation": 48, "outro": 42}  # fmt: skip
        if lead:
            level.update({"intro": 50, "theme": 54, "interlude": 48})
        lift = 12 if slug == "strings" else 0
        for s in self.sections:
            if s.texture not in level:
                continue
            for chord, ab, beats, bar in segments(s):
                vel = level[s.texture] + (5 * bar if s.role == "build" else 0)
                tones = voicing(tonic, chord)
                if spread:
                    tones = [tones[0], tones[2], tones[1] + 12, tones[3]]
                for pitch in tones[1:] if not lead else tones:
                    part.add(ab, beats, pitch + lift, vel, overlap=0.06)
                if lead:
                    part.add(ab, beats, low_root(tonic, chord) + 12, vel - 4, overlap=0.06)
                part.cc(self.clock.tm(ab), 11, 96 + (20 if s.role == "peak" else 0))
        colour = 3 if self.spec.mode == "minor" else 4
        for interval in (0, colour, 7):
            part.add(self.final, self._hold(6.0),
                     48 + tonic + interval + lift, 44, jitter=0.0)  # fmt: skip

    def _strum(self) -> None:
        """A guitar beside a piano: picked chord notes, strummed at the climax."""
        part, tonic = self.parts["guitar"], self.spec.tonic
        for s in self.sections:
            if s.texture in ("intro", "theme", "interlude", "build", "outro"):
                continue
            order = ([0, 2, 1, 3, 2, 1, 3, 2], [0, 1, 2, 3, 2, 1, 2, 3])[self._var("guitar") % 2]
            for chord, ab, beats, _bar in segments(s):
                v = voicing(tonic, chord)
                if s.role == "peak":
                    for offset, length in ((0.0, 1.5), (1.5, 1.5), (3.0, 1.0)):
                        if offset < beats:
                            for k, pitch in enumerate(v):
                                part.add(ab + offset, length, pitch, 72, late=0.012 * k)
                else:
                    for i, k in enumerate(order[: int(beats * 2)]):
                        part.add(ab + i * 0.5, 1.0, v[k], 58 + (4 if i % 4 == 0 else 0))

    def _low_line(self, slug: str) -> None:
        """A cello under the band: long roots, the fifth as a passing note."""
        part, tonic = self.parts[slug], self.spec.tonic
        level = {"counter": 62, "development": 68, "build": 70, "peak": 84, "resolution": 60,
                 "bridge": 64, "variation": 64, "outro": 54}  # fmt: skip
        for s in self.sections:
            if s.texture not in level:
                continue
            for chord, ab, beats, bar in segments(s):
                root = low_root(tonic, chord) + 12
                vel = level[s.texture] + (4 * bar if s.role == "build" else 0)
                moving = self._var(slug) % 2 == 1 and s.role not in ("resolution", "outro")
                if beats == 4 and (moving or s.role in ("development", "peak")):
                    part.sing(ab, 3, root, vel)
                    part.sing(ab + 3, 1, root + 7, vel - 8)
                else:
                    part.sing(ab, beats, root, vel)
        part.sing(self.final, self._hold(6.5), low_root(tonic, (0, "m")) + 12,
                  56, fade=True, jitter=0.0)  # fmt: skip

    def _bass(self) -> None:
        part, tonic, style = self.parts["bass"], self.spec.tonic, self.spec.style
        level = {"a": 74.0, "rnb": 78.0, "dev": 76.0, "build": 74.0, "peak": 88.0, "outro": 66.0,
                 "walk": 80.0}  # fmt: skip
        by_texture = {"theme": "a", "counter": "rnb", "development": "dev", "build": "build",
                      "peak": "peak", "resolution": "a", "outro": "outro", "bridge": "a",
                      "variation": "rnb", "interlude": "outro"}  # fmt: skip
        swap = ({}, {"a": "rnb", "rnb": "dev", "dev": "a"}, {"a": "dev", "rnb": "a", "dev": "rnb"})[
            self._var("bass") % 3
        ]
        for index, s in enumerate(self.sections):
            kind = by_texture.get(s.texture)
            if kind is None:
                continue
            kind = swap.get(kind, kind)
            if style == "ambient":
                kind = "outro"
            elif style == "jazz" and kind not in ("outro", "build"):
                kind = "walk"
            segs = segments(s)
            for j, (chord, ab, beats, bar) in enumerate(segs):
                r = low_root(tonic, chord)
                fifth = r + 7 if r + 7 <= 45 else r - 5
                vel = level[kind] - (8 if s.role == "resolution" else 0)
                if kind == "outro":
                    fade = 2.0 * bar if s.role == "outro" else 0.0
                    part.add(ab, beats, r, vel - fade, jitter=0.004)
                elif kind == "walk":
                    after = segs[j + 1][0] if j + 1 < len(segs) else None
                    if after is None and index + 1 < len(self.sections):
                        after = chord_at(self.sections[index + 1].harmony[0], 1)
                    approach = (low_root(tonic, after) if after else r) - 1
                    steps = [r, r + third(chord[1]), fifth, approach]
                    if beats == 2:
                        steps = [r, approach]
                    for i, pitch in enumerate(steps):
                        part.add(ab + i, 0.95, pitch, vel - (0 if i == 0 else 6), jitter=0.006)
                elif beats == 2:
                    part.add(ab, 1.5, r, vel, jitter=0.004)
                    part.add(ab + 1.5, 0.5, fifth, vel - 10, jitter=0.004)
                elif kind == "a":
                    part.add(ab, 3, r, vel, jitter=0.004)
                    part.add(ab + 3, 1, fifth, vel - 10, jitter=0.004)
                elif kind == "rnb":
                    part.add(ab, 1.5, r, vel, jitter=0.004)
                    part.add(ab + 1.5, 1.5, r, vel - 8, jitter=0.004)
                    part.add(ab + 3, 1, fifth, vel - 6, jitter=0.004)
                elif kind == "dev":
                    part.add(ab, 2, r, vel, jitter=0.004)
                    part.add(ab + 2, 1, r + 12, vel - 8, jitter=0.004)
                    part.add(ab + 3, 1, fifth, vel - 6, jitter=0.004)
                elif kind == "build":
                    progress = (ab - at(s.first)) / (4 * s.bars)
                    for beat in range(4):
                        part.add(ab + beat, 0.9, r, vel + 22 * (progress + beat / 16), jitter=0.004)
                else:  # peak
                    part.add(ab, 1, r, vel, jitter=0.004)
                    part.add(ab + 1.5, 0.5, r, vel - 10, jitter=0.004)
                    part.add(ab + 2, 1, r + 12, vel - 4, jitter=0.004)
                    part.add(ab + 3, 0.5, fifth, vel - 8, jitter=0.004)
                    part.add(ab + 3.5, 0.5, r + 12, vel - 10, jitter=0.004)
        root = low_root(tonic, (0, "m"))
        part.add(self.final, self._hold(6.5),
                 root if root >= 33 else root + 12, 62, jitter=0.0, late=0.02)  # fmt: skip

    def _drums(self) -> None:
        part, style = self.parts["drums"], self.spec.style
        swing16 = 0.035 if style == "ballad" else 0.0
        by_texture = {"counter": "a", "development": "b", "build": "build", "peak": "peak",
                      "bridge": "b", "variation": "a"}  # fmt: skip
        if style == "pop":
            by_texture["theme"] = "a"
        if self._var("drums") % 2 == 1:  # another version: the grooves trade places
            by_texture.update({"counter": "b", "development": "a", "bridge": "a", "variation": "b"})
        if self._var("drums") % 3 == 2:
            by_texture.setdefault("theme", "b")

        def hit(ab: float, pitch: int, velocity: float) -> None:
            late = swing16 * self.clock.beat if round(ab * 4) % 2 == 1 else 0.0
            part.add(ab, 0.25, pitch, velocity, jitter=0.003, late=late)

        def hats(ab: float, loud: float, soft: float, open_last: bool = False) -> None:
            for i in range(8):
                pitch = OPEN_HAT if open_last and i == 7 else HAT
                hit(ab + i * 0.5, pitch, (loud if i % 2 == 0 else soft) + (4 if i == 0 else 0))

        def swing(ab: float, loud: float) -> None:
            for beat in (0, 1, 1.5, 2, 3, 3.5):
                hit(ab + beat, RIDE, loud - (14 if beat % 1 else 0) + (4 if beat in (1, 3) else 0))
            for beat in (1, 3):
                hit(ab + beat, PEDAL_HAT, loud - 16)
            hit(ab, KICK, loud - 22)

        for s in self.sections:
            kind = by_texture.get(s.texture)
            if s.role == "resolution":
                kind = "res"
            if style == "ambient":
                kind = "res2" if kind in ("peak", "build") else None
            if kind is None:
                continue
            snare = SNARE if style == "pop" else STICK
            for k in range(s.bars):
                ab = at(s.first + k)
                last = k == s.bars - 1
                if s.role == "resolution" and k >= 4:
                    if k < 6:
                        hit(ab, KICK, 60 - 8 * (k - 4))
                    for beat in range(4):
                        hit(ab + beat, PEDAL_HAT, 38 - 6 * (k - 4))
                elif style == "jazz" and kind in ("a", "b", "res"):
                    swing(ab, {"a": 66.0, "b": 60.0, "res": 54.0}[kind])
                    if kind == "a" and k % 2:
                        hit(ab + 3.5, SNARE, 34)
                elif kind == "a":
                    for pos, vel in ((0, 84), (1.75, 62), (2.5, 76)):
                        hit(ab + pos, KICK, vel)
                    for beat in (1, 3):
                        hit(ab + beat, snare, 70)
                    hats(ab, 52, 34, open_last=last)
                    hit(ab + 3.75, HAT, 26)
                elif kind == "b":
                    for pos, vel in ((0, 78), (2.5, 68), *(((1.75, 56),) if k % 2 else ())):
                        hit(ab + pos, KICK, vel)
                    hit(ab + 1, snare, 50)
                    hit(ab + 3, snare, 64)
                    hats(ab, 44, 28)
                elif kind == "build":
                    grow = 12.0 * k * 4 / s.bars
                    for beat in range(4):
                        hit(ab + beat, KICK, 66 + grow + 2 * beat)
                    if last:
                        for i in range(4):
                            hit(ab + i * 0.5, HAT, 60 if i % 2 == 0 else 44)
                        for i in range(8):  # sixteenth-note snare crescendo into the climax
                            hit(ab + 2 + i * 0.25, SNARE, 44 + 8 * i)
                    else:
                        hats(ab, 46 + grow / 2, 30 + grow / 2)
                        hit(ab + 3, STICK, 62 + grow / 2)
                elif kind == "peak":
                    if k % 4 == 0:
                        hit(ab, CRASH, 88 if k == 0 else 78)
                    for pos, vel in ((0, 96), (1.75, 72), (2.5, 88),
                                      *(((3.75, 68),) if k % 2 else ())):  # fmt: skip
                        hit(ab + pos, KICK, vel)
                    for beat in (1, 3):
                        hit(ab + beat, SNARE, 90)
                    hit(ab + 2.25, SNARE, 30)  # ghost note
                    if last:
                        for i in range(6):
                            hit(ab + i * 0.5, HAT, 62 if i % 2 == 0 else 44)
                        fill = ((SNARE, 92), (TOM_HIGH, 86), (TOM_MID, 82), (TOM_LOW, 78))
                        for i, (pitch, vel) in enumerate(fill):
                            hit(ab + 3 + i * 0.25, pitch, vel)
                    else:
                        hats(ab, 62, 44, open_last=k % 2 == 1)
                elif kind == "res":
                    for pos, vel in ((0, 74), (2.5, 62)):
                        hit(ab + pos, KICK, vel)
                    for beat in (1, 3):
                        hit(ab + beat, STICK, 58)
                    hats(ab, 40, 26)
                else:  # res2: a pulse only
                    hit(ab, KICK, 56)
                    for beat in range(4):
                        hit(ab + beat, PEDAL_HAT, 36)

    # --- the score ----------------------------------------------------------------------------
    def compose(self) -> dict[str, Any]:
        spec = self.spec
        self._melodies()
        for slug in spec.instruments:
            if slug == self.chords and slug in ("piano", "guitar"):
                self._keys(slug)
            elif slug in ("synth", "strings") and slug not in (self.theme, self.second):
                self._pad(slug, lead=slug == self.chords)
            elif slug == self.chords:
                self._pad(slug, lead=True)
            elif slug == "guitar" and slug not in (self.theme, self.second):
                self._strum()
            elif slug == "cello" and slug not in (self.theme, self.second):
                self._low_line(slug)
            elif slug == "bass":
                self._bass()
            elif slug == "drums":
                self._drums()
        parts = []
        for slug in spec.instruments:
            part, info = self.parts[slug], INSTRUMENTS[slug]
            lufs = float(info["lufs"])
            if slug == self.theme and slug != "piano":
                lufs = max(lufs, -21.0)
            program = 32 if slug == "bass" and spec.style == "jazz" else int(info["program"])
            controls = [*part.controls, Control(self.end, 7, 100, part.channel)]
            parts.append({
                "name": info["label"], "slug": slug, "program": program, "channel": part.channel,
                "notes": sorted(part.notes, key=lambda n: n.start), "controls": controls,
                "score": sorted(part.score),
                "target_lufs": lufs, "highpass_hz": int(info["hp"]), "pan": int(info["pan"]),
                "reverb_send": int(info["reverb"]),
            })  # fmt: skip
        tm = self.clock.tm
        sections = [
            {"name": s.name, "role": s.role, "first_bar": s.first, "last_bar": s.first + s.bars - 1,
             "start_s": round(tm(at(s.first)), 3), "end_s": round(tm(at(s.first + s.bars)), 3)}
            for s in self.sections
        ]  # fmt: skip
        sections.append({"name": "Final chord", "role": "final", "first_bar": self.bars + 1,
                         "last_bar": self.bars + 1, "start_s": round(tm(self.final), 3),
                         "end_s": round(self.end, 3)})  # fmt: skip
        key = f"{KEY_NAMES[spec.tonic]} {spec.mode}"
        silent = [p["name"] for p in parts if not p["notes"]]
        decisions = [
            f"{key}, {spec.bpm:g} bpm, 4/4, {self.bars + 1} bars: "
            + ", ".join(f"{s.name} ({s.bars})" for s in self.sections) + ", final chord.",
            "Chords: " + (INSTRUMENTS[self.chords]["label"] if self.chords else "none")
            + "; theme: " + (INSTRUMENTS[self.theme]["label"] if self.theme else "none")
            + "; counter-melody, development and climax: "
            + (INSTRUMENTS[self.second]["label"] if self.second else "the theme instrument") + ".",
            "Melodies are written by rule from the seed: chord tones on beats 1 and 3, joined by "
            "steps of the scale. Timing and velocity carry small seeded variations.",
        ]  # fmt: skip
        if self.bars >= 8:
            decisions.append("The last three bars slow down into a held final chord.")
        if silent:
            decisions.append("No part was written for: " + ", ".join(silent) + ".")
        if spec.form == "song":
            decisions.append(
                "Song form: the theme is played in the introduction and the ending; in the verse "
                "and the chorus the melody is left to the singer and the second instrument holds "
                "soft chord tones under the voice."
            )
        return {
            "title": spec.title, "bpm": spec.bpm, "meter": "4/4", "key": key, "style": spec.style,
            "seed": spec.seed, "bars": self.bars + 1, "total_s": round(self.end, 3),
            "sections": sections, "parts": parts,
            "bar_starts_s": [round(tm(at(b)), 4) for b in range(1, self.bars + 2)],
            "reverb": {"room-size": 0.72, "damp": 0.3, "width": 0.8, "level": 0.55},
            "roles": {"chords": self.chords, "theme": self.theme, "second": self.second},
            "decisions": decisions,
        }  # fmt: skip


def compose(spec: Spec) -> dict[str, Any]:
    """The whole piece: parts as notes and controller changes in seconds, sections, decisions."""
    return Composer(spec).compose()
