"""Vocal-first arrangement (Phase 5C, ADR-0034): the written score, re-voiced around a singer.

Works on the composer's written score (`part["score"]`: beat, beats, pitch, written velocity)
and a vocal phrase map; the result is a new written score for the piano and the violin that
the performance layer then plays. The original rows are kept in `part["written"]`, so the
instrumental arrangement is never lost (mode "instrumental" is the score as written).

While the singer sings (each phrase, from a half beat before it to a quarter beat after):

- **Piano.** The bass (lowest note of each chord) is never touched, so the harmony and its
  pulse stay. Notes inside the voice's register window (the phrase's sung range, from its
  15th to 85th percentile) move an octave out of it, below when that stays clear of the bass,
  else above; a note that would double a sung pitch moves or goes. Single right-hand notes
  off the beat (melodic movement, the piano's own tune) are left out from
  `piano_under_voice` 0.3; from `THIN_FROM` chord tones doubled in another octave go too (a
  lighter texture). The top voice is played softer, more the more the piano steps back.
  `piano_under_voice` 0 leaves the piano as written.
- **Violin.** Only long notes stay (sustained harmony, at least two beats), moved out of the
  voice's window; shorter notes (a competing line) are left out. Or no violin at all
  (`violin_under_voice="silent"`).

Between phrases (a rest of at least `RESPONSE_BEATS`):

- **Violin answers** with the tail of the singer's last phrase, two to four notes in its own
  register, ending before the singer comes back; when the singer's notes are not reliable, a
  short line on the chord tones. Long rests go to the violin, shorter ones to a piano fill.
- **Into a climax** (a "peak" section), the violin swells: the note it already holds into the
  climax gets a crescendo (`part["swells"]`, played by the performance layer), or, when it
  is not playing there, a sustained chord tone is added for it.

Nothing here is random; the same inputs give the same arrangement. Sections listed in
`reduce_melody_sections` are thinned like a sung phrase even where nobody sings.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from xsample.generation.performance import BeatMap
from xsample.generation.phrase_map import PhraseMap

RESPONSE_BEATS = 1.5  # a rest at least this long can take an answer
VIOLIN_LOW, VIOLIN_HIGH = 55, 88
PIANO_FLOOR = 55  # a note moved below this crowds the left hand (mud); it goes up instead
PIANO_CEILING = 84  # moved higher than this, a chord tone becomes a glassy top line
# From this much stepping back, chord tones doubled in another octave are left out under the
# voice (a lighter texture); below it the chord keeps its body and only what sits in the
# voice's register moves.
THIN_FROM = 0.7
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
PLAN_WINDOW = (60, 72)  # before anything is sung: a typical lead register


@dataclass(frozen=True)
class Settings:
    mode: str = "vocal"  # "vocal" or "instrumental" (the score as written)
    piano_under_voice: float = 0.5  # 0 = as written .. 1 = the piano steps back the most
    violin_under_voice: str = "sustain"  # "sustain", "silent" or "as_written"
    violin_answers: bool = True
    reduce_melody_sections: tuple[str, ...] = ()


@dataclass
class Report:
    piano_moved: int = 0
    piano_left_out: int = 0
    piano_doublings_avoided: int = 0
    piano_fills: int = 0
    violin_moved: int = 0
    violin_left_out: int = 0
    violin_answers: int = 0
    violin_swells: int = 0
    windows: list[dict[str, Any]] = field(default_factory=list)
    rests_considered: list[dict[str, Any]] = field(default_factory=list)


class _Clock:
    def __init__(self, score: dict[str, Any]) -> None:
        self.map = BeatMap(score["bar_starts_s"], float(score["bpm"]))
        self.grid = [
            self.map.seconds(b / 4) for b in range(0, 4 * 4 * (len(score["bar_starts_s"]) + 2))
        ]

    def beat(self, seconds: float) -> float:
        """Inverse of BeatMap.seconds (to a sixteenth, then linear)."""
        i = bisect.bisect_right(self.grid, seconds) - 1
        i = max(0, min(i, len(self.grid) - 2))
        a, b = self.grid[i], self.grid[i + 1]
        return (i + (seconds - a) / max(b - a, 1e-9)) / 4


def _window(phrase_notes: list[Any], fallback: tuple[int, int]) -> tuple[int, int]:
    pitches = [n.midi for n in phrase_notes if n.confidence >= 0.5]
    if len(pitches) < 4:
        return fallback
    return int(np.percentile(pitches, 15)), int(np.percentile(pitches, 85))


def arrange(score: dict[str, Any], pmap: PhraseMap, settings: Settings) -> Report:
    """Rewrite the piano's and the violin's written score in place (originals in "written")."""
    report = Report()
    for part in score["parts"]:
        if part.get("score") is None:
            continue
        # Always from the score as written: arranging twice is arranging once.
        if "written" not in part:
            part["written"] = [list(r) for r in part["score"]]
        part["score"] = [list(r) for r in part["written"]]
        part.pop("swells", None)
    if settings.mode != "vocal":
        return report
    clock = _Clock(score)
    tonic = int(score.get("spec", {}).get("tonic", score.get("tonic", 0)))
    mode = str(score.get("spec", {}).get("mode", score.get("mode", "major")))
    scale = {(tonic + d) % 12 for d in SCALES.get(mode, SCALES["major"])}
    overall = pmap.low_midi()
    fallback = (
        PLAN_WINDOW
        if overall is None
        else _window([n for p in pmap.phrases for n in p.notes], PLAN_WINDOW)
    )
    # Spans (in beats) where the instruments step back, each with its register window.
    spans: list[tuple[float, float, tuple[int, int], list[Any]]] = []
    for p in pmap.phrases:
        win = _window(p.notes, fallback)
        a, b = clock.beat(p.start_s) - 0.5, clock.beat(p.end_s) + 0.25
        spans.append((a, b, win, p.notes))
        report.windows.append({"start_s": p.start_s, "end_s": p.end_s, "section": p.section,
                               "register": [win[0], win[1]], "source": p.source})  # fmt: skip
    for s in score["sections"]:
        if s["name"] in settings.reduce_melody_sections:
            a, b = clock.beat(float(s["start_s"])), clock.beat(float(s["end_s"]))
            spans.append((a, b, fallback, []))

    def span_at(
        beat: float, length: float = 0.0
    ) -> tuple[float, float, tuple[int, int], list[Any]] | None:
        for sp in spans:
            if beat < sp[1] and beat + max(length, 1e-6) > sp[0]:
                return sp
        return None

    piano = next((p for p in score["parts"] if p["slug"] == "piano" and p.get("score")), None)
    violin = next((p for p in score["parts"] if p["slug"] == "violin" and p.get("score")), None)
    if piano is not None and settings.piano_under_voice > 0:
        _piano(piano, span_at, settings, report, clock, pmap)
    if violin is not None:
        _violin(violin, span_at, settings, report)
    rests = [(clock.beat(a), clock.beat(b), a, b) for a, b in pmap.rests(0.0)]
    for i, (a, b, a_s, b_s) in enumerate(rests):
        length = b - a
        row: dict[str, Any] = {"start_s": round(a_s, 2), "end_s": round(b_s, 2),
                               "beats": round(length, 2)}  # fmt: skip
        if length < 1.0:
            row["used"] = "too short for an answer"
        elif violin is not None and settings.violin_answers and length >= RESPONSE_BEATS:
            prev = pmap.phrases[i] if i < len(pmap.phrases) else None
            added = _answer(violin, a, b, prev.notes if prev else [], scale, prev)
            report.violin_answers += 1 if added else 0
            row["used"] = "violin answer" if added else "violin: no room"
        elif piano is not None:
            added = _fill(piano, a, b, scale, pmap.phrases[i] if i < len(pmap.phrases) else None)
            report.piano_fills += 1 if added else 0
            row["used"] = "piano fill" if added else "piano: already moving"
        report.rests_considered.append(row)
    if violin is not None and settings.violin_under_voice != "silent":
        _swells(violin, piano, score, clock, scale, report, span_at)
    return report


def _piano(part: dict[str, Any], span_at: Any, s: Settings, report: Report, clock: _Clock,
           pmap: PhraseMap) -> None:  # fmt: skip
    rows = sorted(part["score"])
    groups: dict[float, list[list[float]]] = {}
    for r in rows:
        groups.setdefault(r[0], []).append(list(r))
    out: list[list[float]] = []
    for beat, chord in sorted(groups.items()):
        chord.sort(key=lambda r: r[2])
        sp = span_at(beat)  # by onset: a chord struck before the singer comes in is left alone
        if sp is None:
            out += chord
            continue
        lo, hi = sp[2]
        bass = chord[0]
        kept = [bass]
        pitches = {int(bass[2])}
        t0, t1 = clock.map.seconds(beat), clock.map.seconds(beat + chord[0][1])
        sung = {n.midi for n in sp[3] if n.confidence >= 0.5 and t0 < n.end_s and t1 > n.start_s}
        single = len(chord) == 1
        off_beat = abs(beat - round(beat)) > 1e-6
        if single and off_beat and bass[2] >= 55 and s.piano_under_voice >= 0.3:
            report.piano_left_out += 1  # a melodic passing note of the right hand
            continue
        if single:
            out.append(bass)
            continue
        for r in chord[1:]:
            p = int(r[2])
            if p % 12 in {q % 12 for q in pitches} and s.piano_under_voice >= THIN_FROM:
                report.piano_left_out += 1  # a doubled chord tone: less density under the voice
                continue
            inside = lo - 1 <= p <= hi + 1
            doubles = any(p % 12 == m % 12 and abs(p - m) <= 12 for m in sung)
            if not inside and not doubles:
                kept.append(r)
                pitches.add(p)
                continue
            moved = None
            for cand in (p - 12, p + 12, p - 24, p + 24):
                clear = not (lo - 1 <= cand <= hi + 1)
                no_double = not any(cand % 12 == m % 12 and abs(cand - m) <= 12 for m in sung)
                if (clear and no_double and cand >= PIANO_FLOOR and cand > bass[2]
                        and cand not in pitches and cand <= PIANO_CEILING):  # fmt: skip
                    moved = cand
                    break
            if doubles:
                report.piano_doublings_avoided += 1
            if moved is None:
                report.piano_left_out += 1
                continue
            report.piano_moved += 1
            kept.append([r[0], r[1], moved, r[3]])
            pitches.add(moved)
        kept.sort(key=lambda r: r[2])
        if len(kept) > 1:  # the top voice steps back a little; the bass keeps the pulse
            top = kept[-1]
            top[3] = round(max(1.0, top[3] - 6.0 * s.piano_under_voice), 1)
        out += kept
    part["score"] = sorted(out)


def _violin(part: dict[str, Any], span_at: Any, s: Settings, report: Report) -> None:
    if s.violin_under_voice == "as_written":
        return
    out: list[list[float]] = []
    for r in sorted(part["score"]):
        sp = span_at(r[0], r[1])
        if sp is None:
            out.append(list(r))
            continue
        if s.violin_under_voice == "silent" or r[1] < 2.0:
            report.violin_left_out += 1
            continue
        lo, hi = sp[2]
        p = int(r[2])
        if lo - 1 <= p <= hi + 1:
            above = [c for c in (p + 12, p + 24) if c > hi + 2 and c <= 84]
            below = [c for c in (p - 12,) if VIOLIN_LOW <= c < lo - 2]
            options = above or below
            if not options:
                report.violin_left_out += 1
                continue
            p = options[0]
            report.violin_moved += 1
        out.append([r[0], r[1], p, round(max(1.0, r[3] - 8.0), 1)])
    part["score"] = sorted(out)


def _sounding(rows: list[list[float]], a: float, b: float) -> set[int]:
    return {int(r[2]) % 12 for r in rows if r[0] < b and r[0] + r[1] > a}


def _nearest(pc_set: set[int], scale: set[int], target: int, lo: int, hi: int) -> int:
    choices = [m for m in range(lo, hi + 1) if m % 12 in (pc_set or scale)]
    return min(choices, key=lambda m: (abs(m - target), m)) if choices else target


def _answer(violin: dict[str, Any], a: float, b: float, notes: list[Any], scale: set[int],
            prev: Any) -> bool:  # fmt: skip
    """Two to four notes in the rest a..b (beats), echoing the end of the sung phrase. A held
    note (a pad under the voice) gives way: it ends where the answer starts and the violin
    stays out until its next written note (no entry under the singer's next word); a moving
    line already there keeps the rest."""
    start, end = a + 0.25, b - 0.5
    if end - start < 1.0:
        return False
    there = [r for r in violin["score"] if r[0] < end and r[0] + r[1] > start]
    if any(r[1] < 2.0 for r in there):
        return False
    kept = [r for r in violin["score"] if r not in there]
    for r in there:
        if start - r[0] >= 1.0:
            kept.append([r[0], round(start - r[0], 4), r[2], r[3]])
    violin["score"] = kept
    tail = [n.midi for n in notes if n.confidence >= 0.5][-3:]
    if not tail:
        tail = [76, 74, 72]
    shift = 12 * round((72 - float(np.mean(tail))) / 12)  # into the violin's singing register
    pitches = [_snap(m + shift, scale) for m in tail]
    count = max(2, min(len(pitches), int((end - start) / 0.5)))
    pitches = pitches[-count:]
    step = 0.5
    level = 52 + 10 * (prev.intensity if prev is not None else 0.5)
    rows = []
    for k, m in enumerate(pitches):
        at = start + k * step
        length = step if k < len(pitches) - 1 else max(step, end - at)
        rows.append([round(at, 4), round(length, 4), int(m), round(level - 2 * k, 1)])
    violin["score"] = sorted([*violin["score"], *rows])
    return True


def _snap(m: int, scale: set[int]) -> int:
    for d in (0, -1, 1, -2, 2):
        if (m + d) % 12 in scale:
            return max(VIOLIN_LOW, min(VIOLIN_HIGH, m + d))
    return m


def _fill(piano: dict[str, Any], a: float, b: float, scale: set[int], prev: Any) -> bool:
    """A short descending line in the rest, on the chord the piano is holding."""
    start, end = a + 0.25, b - 0.5
    if end - start < 1.0:
        return False
    moving = [r for r in piano["score"] if start <= r[0] < end and r[2] >= 60]
    if len({r[0] for r in moving}) >= 3:
        return False  # the piano already moves here
    chord = _sounding(piano["score"], start, end)
    top = _nearest(chord, scale, 76, 69, 81)
    line = [top]
    while len(line) < min(4, int((end - start) / 0.5)):
        nxt = line[-1] - 1
        while nxt % 12 not in scale:
            nxt -= 1
        line.append(nxt)
    level = 50 + 8 * (prev.intensity if prev is not None else 0.5)
    rows = []
    for k, m in enumerate(line):
        length = 0.5 if k < len(line) - 1 else round(end - start - 0.5 * k, 4)
        rows.append([round(start + 0.5 * k, 4), length, int(m), round(level, 1)])
    piano["score"] = sorted([*piano["score"], *rows])
    return True


def _swells(violin: dict[str, Any], piano: dict[str, Any] | None, score: dict[str, Any],
            clock: _Clock, scale: set[int], report: Report, span_at: Any) -> None:  # fmt: skip
    """A sustained note swelling into each climax the violin does not already lead into."""
    swells = violin.setdefault("swells", [])
    for s in score["sections"]:
        if s.get("role") != "peak":
            continue
        at = clock.beat(float(s["start_s"]))
        a = at - 2.0
        held = [r for r in violin["score"] if r[0] <= a and r[0] + r[1] >= at - 0.25]
        if held:  # a note already leads into the climax: it swells instead
            swells.append([round(float(held[-1][0]), 4), float(held[-1][1])])
            report.violin_swells += 1
            continue
        if any(r[0] < at and r[0] + r[1] > a for r in violin["score"]):
            continue
        chord = _sounding((piano or {}).get("score") or [], at, at + 1.0)
        sp = span_at(a, 2.25)
        if sp is None:
            pitch = _nearest(chord, scale, 69, 64, 76)
        else:  # the singer is singing here: above the voice's register
            pitch = _nearest(chord, scale, sp[2][1] + 5, sp[2][1] + 3, 84)
        violin["score"] = sorted([*violin["score"], [round(a, 4), 2.25, pitch, 50.0]])
        swells.append([round(a, 4), 2.25])
        report.violin_swells += 1
