"""Vocal phrase map (Phase 5C, ADR-0034): where the singer sings, rests, and roughly what.

One reusable description of a vocal performance, read by the vocal-first arranger
(`arrange.py`) and the vocal-first mix (`vocal_mix.py`):

- **phrases**: start and end (seconds), section, intensity (0-1, relative loudness among the
  phrases), the sung notes found in it, and where its timing came from;
- **rests**: the gaps between phrases (where instruments may answer);
- **planned sections**: which sections the lyrics put words in, and how many lines.

Timing sources, never mixed up:

- `"plan"`: section spans from the lyric plan (the words are meant to be there). Reliable for
  *where singing is allowed*, not for where each phrase starts.
- `"audio"`: phrase edges and notes measured from the vocal take (loudness envelope, YIN
  pitch). These are **estimates**: ACE-Step chooses its own melody and timing, and the engine
  has no speech recognition, so no syllable or word timing is claimed. Notes carry a
  confidence (pitch stability).

`verified` stays False unless a human or a recognised alignment confirms the timing; nothing
in the engine sets it today.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from xsample.generation import vocals

VERSION = 1
HOP_S = 0.01
ACTIVE_DB = 25.0  # within this of the voice's loud level (95th percentile) = singing
REST_S = 0.35  # a gap at least this long separates two phrases (a breath or a rest)
MIN_PHRASE_S = 0.4
MIN_NOTE_S = 0.08


@dataclass
class SungNote:
    start_s: float
    end_s: float
    midi: int
    confidence: float  # fraction of the note's frames within 50 cents of its pitch


@dataclass
class Phrase:
    start_s: float
    end_s: float
    section: str
    intensity: float  # 0..1 among this take's phrases (relative loudness)
    loudness_db: float  # mean envelope level while singing (dBFS, not LUFS)
    notes: list[SungNote] = field(default_factory=list)
    source: str = "audio"
    verified: bool = False

    @property
    def low_midi(self) -> int | None:
        """A low edge of the sung register in this phrase (15th percentile, confident notes)."""
        pitches = [n.midi for n in self.notes if n.confidence >= 0.5]
        return int(np.percentile(pitches, 15)) if pitches else None


@dataclass
class PhraseMap:
    phrases: list[Phrase]
    planned_sections: list[dict[str, Any]]  # name, start_s, end_s, lines
    offset_s: float = 0.0  # where the vocal file starts on the piece's clock
    source: str = "audio"
    version: int = VERSION

    def rests(self, min_s: float = REST_S) -> list[tuple[float, float]]:
        """Gaps between consecutive phrases inside the sung part of the piece."""
        out = []
        for a, b in zip(self.phrases, self.phrases[1:], strict=False):
            if b.start_s - a.end_s >= min_s:
                out.append((a.end_s, b.start_s))
        return out

    def spans(self) -> list[tuple[float, float]]:
        return [(p.start_s, p.end_s) for p in self.phrases]

    def low_midi(self) -> int | None:
        pitches = [n.midi for p in self.phrases for n in p.notes if n.confidence >= 0.5]
        return int(np.percentile(pitches, 15)) if pitches else None

    def notes_between(self, a: float, b: float) -> list[SungNote]:
        return [n for p in self.phrases for n in p.notes if n.start_s < b and n.end_s > a]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PhraseMap:
        phrases = [
            Phrase(**{**p, "notes": [SungNote(**n) for n in p.get("notes", [])]})
            for p in data.get("phrases", [])
        ]
        return cls(phrases, list(data.get("planned_sections", [])),
                   float(data.get("offset_s", 0.0)), str(data.get("source", "audio")),
                   int(data.get("version", VERSION)))  # fmt: skip


def _section(sections: list[dict[str, Any]], t: float) -> str:
    for s in sections:
        if float(s["start_s"]) <= t < float(s["end_s"]):
            return str(s["name"])
    return ""


def _notes(f0: np.ndarray, start: int, end: int, offset: float) -> list[SungNote]:
    """Sung notes in frames start..end: runs of voiced frames that stay near one pitch."""
    out: list[SungNote] = []
    midi = np.full(len(f0), np.nan)
    voiced = f0 > 0
    midi[voiced] = 69 + 12 * np.log2(f0[voiced] / 440.0)
    i = start
    while i < end:
        if not np.isfinite(midi[i]):
            i += 1
            continue
        j = i
        while (
            j + 1 < end
            and np.isfinite(midi[j + 1])
            and abs(midi[j + 1] - np.nanmedian(midi[i : j + 1])) < 0.7
        ):
            j += 1
        if (j - i + 1) * HOP_S >= MIN_NOTE_S:
            seg = midi[i : j + 1]
            pitch = round(float(np.median(seg)))
            conf = float(np.mean(np.abs(seg - pitch) < 0.5))
            out.append(SungNote(round(offset + i * HOP_S, 3), round(offset + (j + 1) * HOP_S, 3),
                                pitch, round(conf, 2)))  # fmt: skip
        i = j + 1
    return out


def from_audio(
    audio: np.ndarray,
    rate: int,
    sections: list[dict[str, Any]],
    placed: list[vocals.Placed] | None = None,
    offset_s: float = 0.0,
) -> PhraseMap:
    """Phrases and notes measured from a vocal (channels, samples) placed at `offset_s` on the
    piece's clock. Singing outside the planned sections (when a plan is given) is ignored."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    planned = [
        {"name": p.name, "start_s": p.start_s, "end_s": p.end_s, "lines": len(p.lines)}
        for p in (placed or [])
        if p.lines
    ]
    env = vocals._envelope_db(mono, rate, HOP_S)  # the same envelope as the gate
    if not len(env):
        return PhraseMap([], planned, offset_s)
    loud = float(np.percentile(env, 95))
    active = env > loud - ACTIVE_DB
    # Close short gaps (consonants, a quick breath inside a line), then drop short blips.
    gap = int(REST_S / HOP_S)
    runs: list[list[int]] = []
    for i in np.flatnonzero(active):
        if runs and i - runs[-1][1] <= gap:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    runs = [r for r in runs if (r[1] - r[0] + 1) * HOP_S >= MIN_PHRASE_S]
    allowed = [(p.start_s - 1.0, p.end_s + 2.0) for p in (placed or []) if p.lines]
    x = vocals.resample(mono, rate, 16000) if rate != 16000 else mono
    f0 = vocals.yin(x, 16000)
    phrases: list[Phrase] = []
    for a, b in runs:
        t0, t1 = offset_s + a * HOP_S, offset_s + (b + 1) * HOP_S
        mid = (t0 + t1) / 2
        if allowed and not any(lo <= mid <= hi for lo, hi in allowed):
            continue
        level = float(np.mean(env[a : b + 1][active[a : b + 1]]))
        notes = _notes(f0, a, min(b + 1, len(f0)), offset_s)
        phrases.append(
            Phrase(round(t0, 3), round(t1, 3), _section(sections, mid), 0.0, round(level, 1), notes)
        )
    if phrases:
        levels = np.array([p.loudness_db for p in phrases])
        lo, hi = float(levels.min()), float(levels.max())
        for p in phrases:
            p.intensity = round((p.loudness_db - lo) / (hi - lo), 2) if hi - lo > 1.0 else 0.5
    return PhraseMap(phrases, planned, offset_s, "audio")


def from_plan(sections: list[dict[str, Any]], sung_roles: set[str] | None = None) -> PhraseMap:
    """Before anything is sung: one phrase per section that will carry lyrics (song form's
    verse and chorus). Only where singing is allowed; no rests, no notes."""
    roles = sung_roles or {"theme", "peak"}
    phrases = [
        Phrase(float(s["start_s"]), float(s["end_s"]), str(s["name"]), 0.5, 0.0, [], "plan")
        for s in sections
        if s.get("role") in roles
    ]
    planned = [{"name": p.section, "start_s": p.start_s, "end_s": p.end_s, "lines": None}
               for p in phrases]  # fmt: skip
    return PhraseMap(phrases, planned, 0.0, "plan")
