"""Performance layer: how a written score is played (Phase 5, ADR-0032).

The composer writes a score in beats (`part["score"]`: beat, length in beats, pitch, written
velocity). This module turns it into timed MIDI notes and controller changes for a renderer,
following musical rules instead of random variation. Nothing here is random: the same score
and settings always play the same way, and every deviation has a musical reason:

- **Phrases.** A part is cut into phrases at rests of a beat or more and at section starts;
  long runs without a rest are cut every two bars (an accompaniment breathes with the harmony).
- **Dynamics.** Within a phrase the level rises towards its high point (about 60 % through)
  and relaxes at its end; strong beats are slightly weightier than weak ones; the written
  velocity (the composer's section level and crescendos) stays the baseline.
- **Voicing (keyboard).** In a chord the top voice and the bass sound over the inner voices;
  while the singer sings, notes in the vocal register are played softer so the voice has room.
- **Timing.** A phrase moves forward slightly towards its high point and broadens at its end
  (rubato that returns to the beat at each phrase start, so the band never drifts from the
  grid the singer follows); keyboard chords are rolled bottom to top by a few milliseconds and
  the melody note leads the accompaniment slightly.
- **Pedal (keyboard).** Legato pedalling: the pedal is lifted at each harmony change and
  pressed again just after it, and released at phrase ends before a rest.
- **Articulation.** Legato instruments overlap successive notes inside a phrase (slurs) and
  separate at phrase starts (a new bow); short notes in a fast passage are detached
  (staccato); a phrase's last note is held a little longer and fades.
- **Expression (bowed and wind).** Expression (CC11) shapes each note within the phrase
  dynamic; vibrato (CC1) starts late and only on notes long enough to carry it, deeper on
  louder and longer notes.

What this cannot do: give a sample set expression it was not recorded with (a single-layer
SoundFont piano has one timbre at every velocity; a looped violin has no bow changes or real
legato transitions). That is the renderer's limit, documented in docs/V030.md Phase 5.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

from xsample.generation.midi import Control, Note

KEYBOARD = {"piano", "guitar"}
LEGATO = {"violin", "cello", "flute", "strings", "synth"}


@dataclass(frozen=True)
class Settings:
    """How strongly each rule applies. 0 everywhere = a mechanical, quantised playback."""

    phrase_dynamics: float = 1.0  # velocity points at the phrase's high point
    metric_accent: float = 1.0
    voicing: float = 1.0
    rubato: float = 1.0  # fraction of a beat-length change at its strongest (scaled below)
    chord_roll_ms: float = 14.0
    melody_lead_ms: float = 10.0
    pedal: bool = True
    legato_overlap_s: float = 0.045
    phrase_end_hold: float = 0.12  # fraction of the last note added
    vibrato: bool = True
    # Sung spans (seconds) of the vocal: the accompaniment's vocal register is softened there.
    vocal_spans: tuple[tuple[float, float], ...] = ()
    vocal_register: tuple[int, int] = (57, 76)
    vocal_room: float = 8.0  # velocity points taken off notes in the vocal register

    @classmethod
    def mechanical(cls) -> Settings:
        return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0, 0.0, False, (), (57, 76), 0.0)


@dataclass
class Phrase:
    notes: list[list[float]] = field(default_factory=list)  # score rows

    @property
    def start(self) -> float:
        return self.notes[0][0]

    @property
    def end(self) -> float:
        return max(n[0] + n[1] for n in self.notes)


class BeatMap:
    """Beats to seconds from the score's bar starts (keeps the composer's final ritardando)."""

    def __init__(self, bar_starts_s: list[float], bpm: float) -> None:
        self.starts = list(bar_starts_s)
        beat = 60.0 / bpm
        self.lengths = [b - a for a, b in zip(self.starts, self.starts[1:], strict=False)]
        self.lengths.append(self.lengths[-1] * 1.1 if self.lengths else 4 * beat)
        self.tail = 4 * beat

    def seconds(self, beat: float) -> float:
        bar = int(beat // 4)
        if bar >= len(self.starts):
            last = len(self.starts) - 1
            return self.starts[last] + (beat / 4 - last) * self.lengths[last]
        return self.starts[bar] + (beat - 4 * bar) / 4 * self.lengths[bar]


def phrases(score: list[list[float]], section_starts: list[float]) -> list[Phrase]:
    """Phrases of a part: cut at rests of a beat or more, at section starts, and every two
    bars in a run without rests."""
    out: list[Phrase] = []
    current = Phrase()
    sounding_until = -1e9
    for row in sorted(score):
        beat = row[0]
        crossed = any(current.notes and current.start < s <= beat for s in section_starts)
        rest = beat - sounding_until >= 1.0
        too_long = bool(current.notes) and beat - current.start >= 8.0 and beat % 8 < 1e-6
        if current.notes and (crossed or rest or too_long):
            out.append(current)
            current = Phrase()
        current.notes.append(row)
        sounding_until = max(sounding_until, beat + row[1])
    if current.notes:
        out.append(current)
    return out


def _arch(x: float, peak: float = 0.6) -> float:
    """0 at the phrase start, 1 at its high point, -0.6 at its end."""
    if x <= peak:
        return x / peak
    return 1.0 - 1.6 * (x - peak) / (1.0 - peak)


def _metric(beat: float) -> float:
    pos = beat % 4
    if abs(pos) < 1e-6:
        return 1.0
    if abs(pos - 2) < 1e-6:
        return 0.5
    if abs(pos - round(pos)) < 1e-6:
        return 0.0
    return -0.6  # off the beat


def perform(
    part: dict[str, Any],
    bar_starts_s: list[float],
    bpm: float,
    section_starts_bar: list[int],
    settings: Settings | None = None,
) -> tuple[list[Note], list[Control]]:
    """Notes and controller changes (seconds) that play `part["score"]`."""
    s = settings or Settings()
    slug, channel = part["slug"], int(part.get("channel", 0))
    beats = BeatMap(bar_starts_s, bpm)
    beat_s = 60.0 / bpm
    starts = [4.0 * (b - 1) for b in section_starts_bar]
    notes: list[Note] = []
    controls: list[Control] = []
    keyboard, legato = slug in KEYBOARD, slug in LEGATO
    # Notes the arranger marked to swell into the next section (arrange.py): beat -> True.
    swells = {round(float(b), 3) for b, _ in part.get("swells") or []}
    for phrase in phrases(part["score"], starts):
        span = max(1e-6, phrase.end - phrase.start)
        rows = sorted(phrase.notes, key=lambda r: (r[0], r[2]))

        # Rubato: time is pushed forward up to the high point and pulled back at the end; the
        # offset returns to zero at the next phrase (a phrase starts on the beat).
        def shift(beat: float, phrase: Phrase = phrase, span: float = span) -> float:
            x = (beat - phrase.start) / span
            push = -0.03 * min(x / 0.6, 1.0) if x <= 0.6 else -0.03 + 0.11 * (x - 0.6) / 0.4
            return s.rubato * push * beat_s

        chords: dict[float, list[list[float]]] = {}
        for row in rows:
            chords.setdefault(row[0], []).append(row)
        last_start = max(r[0] for r in rows)
        for onset, chord in chords.items():
            chord.sort(key=lambda r: r[2])
            x = (onset - phrase.start) / span
            for k, (beat, length, pitch, velocity) in enumerate(chord):
                vel = (
                    velocity
                    + s.phrase_dynamics * 7.0 * _arch(x)
                    + s.metric_accent * 4 * _metric(beat)
                )
                top, bottom = k == len(chord) - 1, k == 0
                if keyboard and len(chord) > 1:
                    vel += s.voicing * (6.0 if top else 3.0 if bottom else -6.0)
                t0 = beats.seconds(beat) + shift(beat)
                if keyboard and len(chord) > 1:
                    t0 += s.chord_roll_ms / 1000 * k / (len(chord) - 1)
                    if top:
                        t0 -= s.melody_lead_ms / 1000
                lo, hi = s.vocal_register
                if any(a <= t0 < b for a, b in s.vocal_spans) and lo <= pitch <= hi and not top:
                    vel -= s.vocal_room
                end_beat = beat + length
                t1 = beats.seconds(end_beat) + shift(min(end_beat, phrase.end))
                duration = t1 - t0
                if legato and end_beat < phrase.end - 1e-6:
                    duration += s.legato_overlap_s  # slur into the next note
                elif legato:
                    duration -= 0.02 if s.legato_overlap_s else 0.0
                if not legato and length <= 0.5 and bpm >= 90 and s.phrase_dynamics:
                    duration *= 0.6  # detached
                if beat == last_start:
                    duration *= 1.0 + s.phrase_end_hold
                    vel -= 3.0 * s.phrase_dynamics
                notes.append(
                    Note(max(0.0, t0), max(0.06, duration), int(pitch),
                         round(max(12, min(120, vel))), channel)
                )  # fmt: skip
                if legato and s.vibrato:
                    swell = round(float(beat), 3) in swells
                    _expression(controls, t0, duration, vel, x, channel, swell)
        if keyboard and s.pedal:
            _pedal(controls, phrase, beats, shift, channel)
    notes.sort(key=lambda n: n.start)
    controls.sort(key=lambda c: c.time)
    return notes, controls


def _expression(
    controls: list[Control],
    t0: float,
    duration: float,
    vel: float,
    x: float,
    channel: int,
    swell: bool = False,
) -> None:
    """CC11 swell inside the note (bounded by the phrase dynamic) and late vibrato (CC1).
    `swell`: a crescendo through the whole note (into the next section)."""
    level = 70 + 0.45 * vel
    steps = max(2, int(duration / 0.1))
    for i in range(steps + 1):
        y = i / steps
        if swell:
            shape = -1.4 + 2.4 * y  # from well under the note's level up to it
        else:
            shape = (y / 0.35) if y < 0.35 else 1.0 - 0.25 * (y - 0.35) / 0.65
        value = level * (0.82 + 0.18 * shape) * (0.92 + 0.08 * (1 - abs(2 * x - 1)))
        controls.append(Control(max(0.0, t0 + y * duration), 11, int(min(127, value)), channel))
    controls.append(Control(max(0.0, t0 - 0.004), 1, 0, channel))
    if duration > 0.6:
        depth = min(64, 20 + 30 * min(1.0, (duration - 0.6) / 1.5) + 0.12 * (vel - 60))
        for i in range(1, 4):
            controls.append(Control(t0 + 0.28 + 0.1 * i, 1, int(max(0, depth * i / 3)), channel))


def _pedal(
    controls: list[Control], phrase: Phrase, beats: BeatMap, shift: Any, channel: int
) -> None:
    """Legato pedalling: up exactly at each change of bass, down 60 ms later; up at the end."""
    bass_onsets: list[float] = []
    last_bass: float | None = None
    for row in sorted(phrase.notes):
        lowest = min(r[2] for r in phrase.notes if abs(r[0] - row[0]) < 1e-6)
        if row[2] == lowest and lowest != last_bass:
            bass_onsets.append(row[0])
            last_bass = lowest
    for beat in sorted(set(bass_onsets)):
        t = beats.seconds(beat) + shift(beat)
        controls.append(Control(max(0.0, t - 0.01), 64, 0, channel))
        controls.append(Control(t + 0.06, 64, 100, channel))
    end = beats.seconds(phrase.end) + shift(phrase.end)
    controls.append(Control(end + 0.05, 64, 0, channel))


def bass_change_beats(score: list[list[float]]) -> list[float]:
    """Beats where the lowest sounding pitch changes (for tests and reports)."""
    out: list[float] = []
    onsets = sorted({r[0] for r in score})
    last: float | None = None
    for beat in onsets:
        low = min(r[2] for r in score if abs(r[0] - beat) < 1e-6)
        if low != last:
            bisect.insort(out, beat)
            last = low
    return out
