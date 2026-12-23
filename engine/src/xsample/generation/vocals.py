"""Sung vocals over a Structured Composition (Phase 4, ADR-0029).

The composition knows its tempo, key and sections; the lyrics are written per section. This
module turns them into the request ACE-Step 1.5 (`lego`, base model) sings from, and measures
what came back. It does not judge how the voice sounds and it cannot tell whether the words
are the lyrics: that needs a speech recogniser (not installed, see docs/V030.md).

Lyrics format (also what the project stores in `Project.lyrics`)::

    [Main theme]
    Morning light on the window
    ...
    [Climax]
    Hold on, hold on

A tag names a section of the piece (`[Climax]`) or a song part (`[Verse]`, `[Chorus]`, ...),
which is matched to the first section that plays that part and has no lines yet. Lines before
any tag go to the first section that can be sung. Sections without lines are instrumental: the
vocal stem is silenced there (with short fades), so the voice enters with the lyrics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# The song part each composer section plays (the composer writes instrumental forms).
SONG_PART = {
    "intro": "Intro", "theme": "Verse", "counter": "Verse", "variation": "Verse",
    "build": "Pre-Chorus", "peak": "Chorus", "development": "Bridge", "bridge": "Bridge",
    "resolution": "Verse", "interlude": "Interlude", "outro": "Outro", "final": "Outro",
}  # fmt: skip
SINGABLE = {"theme", "counter", "variation", "build", "peak", "development", "bridge",
            "resolution"}  # fmt: skip
ALIASES = {"verse": "Verse", "chorus": "Chorus", "pre-chorus": "Pre-Chorus",
           "prechorus": "Pre-Chorus", "bridge": "Bridge", "hook": "Chorus", "refrain": "Chorus",
           "outro": "Outro", "intro": "Intro"}  # fmt: skip
MAX_LINES = 64
PEAK = 0.3  # -10.5 dBFS: a vocal stem's peak, so that band + voice keep their headroom
MAX_LINE = 120
# The DiT's classifier-free guidance for sung stems. acestep.cpp defaults to 1.0 (no guidance)
# for every model; at 7.0 the median word error rate of lead takes against their lyrics fell
# from about 0.8 to about 0.4 over the same eight seeds (Whisper, docs/V030.md), for about twice
# the generation time.
GUIDANCE = 7.0
UNSUNG = 0.1  # a section with lyrics voiced less than this is "unsung"
# An instrumental section before the first lyrics voiced more than this: the model started
# the verse inside the introduction and the gate drops those words. Phase 4B, 27 takes: the
# takes whose words were in their sections had 1-57 % of the introduction voiced (breaths,
# hums, a pickup); the ones that sang the verse early 67-92 %.
EARLY = 0.65
# Median sung pitch (MIDI) expected for a requested voice: C4-C6 female, C2-G4 male.
REGISTER = {"female": (60, 84), "male": (36, 67)}
_TAG = re.compile(r"^\[(.{1,60})\]$")
# Letters (any script), digits, spaces and ordinary punctuation; nothing that looks like markup.
_LINE = re.compile("^[\\w\\s'’,.!?;:()\\-\"…]+$", re.UNICODE)  # noqa: RUF001
SCALE = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class LyricsError(ValueError):
    """Lyrics that cannot be sung over this piece; the message says why."""


@dataclass
class Placed:
    """The lyrics of one section of the piece."""

    index: int
    name: str
    role: str
    start_s: float
    end_s: float
    lines: list[str] = field(default_factory=list)

    @property
    def part(self) -> str:
        return SONG_PART.get(self.role, "Verse")


def template(sections: list[dict[str, Any]]) -> str:
    """Empty lyrics with one tag per section that can be sung, to fill in."""
    return "\n\n".join(f"[{s['name']}]" for s in sections if s.get("role") in SINGABLE)


def place(lyrics: str, sections: list[dict[str, Any]]) -> list[Placed]:
    """Lyrics per section of the piece. Raises LyricsError with the reason when they don't fit."""
    placed = [Placed(i, str(s["name"]), str(s["role"]), float(s["start_s"]), float(s["end_s"]))
              for i, s in enumerate(sections)]  # fmt: skip
    by_name = {p.name.lower(): p for p in placed}
    current: Placed | None = None
    count = 0
    for raw in lyrics.replace("\r", "").split("\n"):
        line = " ".join(raw.split())
        if not line:
            continue
        tag = _TAG.match(line)
        if tag:
            label = tag.group(1).strip()
            current = by_name.get(label.lower())
            if current is None:
                part = ALIASES.get(re.sub(r"\s*\d+$", "", label.lower()))
                current = next((p for p in placed if p.part == part and p.role in SINGABLE
                                and not p.lines), None)  # fmt: skip
                if current is None:
                    names = ", ".join(p.name for p in placed if p.role in SINGABLE)
                    raise LyricsError(f"[{label}] is not a section of this piece (it has: {names})")
            if current.role not in SINGABLE:
                raise LyricsError(f"The {current.name.lower()} is instrumental in this piece")
            continue
        if len(line) > MAX_LINE:
            raise LyricsError(f"A line is longer than {MAX_LINE} characters")
        if not _LINE.match(line):
            raise LyricsError(f"This line has characters that cannot be sung: {line[:40]}")
        if current is None:
            current = next((p for p in placed if p.role in SINGABLE), None)
            if current is None:
                raise LyricsError("This piece has no section that can be sung")
        current.lines.append(line)
        count += 1
        if count > MAX_LINES:
            raise LyricsError(f"At most {MAX_LINES} lines")
    if count == 0:
        raise LyricsError("There are no lyrics to sing")
    for p in placed:
        seconds = p.end_s - p.start_s
        words = sum(len(x.split()) for x in p.lines)
        # About three words a second is already a fast pop vocal.
        if words > max(4.0, 3.0 * seconds):
            raise LyricsError(
                f"The {p.name.lower()} lasts {seconds:.0f} s; {words} words will not fit"
            )
    return placed


def blocks(text: str) -> list[tuple[str, list[str]]]:
    """Stored lyrics as (tag, lines) in order; lines before any tag have the tag ""."""
    out: list[tuple[str, list[str]]] = []
    for raw in text.replace("\r", "").split("\n"):
        line = " ".join(raw.split())
        if not line:
            continue
        tag = _TAG.match(line)
        if tag:
            out.append((tag.group(1).strip(), []))
        elif out:
            out[-1][1].append(line)
        else:
            out.append(("", [line]))
    return out


def check_lines(lines: list[str]) -> list[str]:
    clean = [" ".join(x.split()) for x in lines if x.strip()]
    if not clean:
        raise LyricsError("There are no lines")
    if len(clean) > 16:
        raise LyricsError("At most 16 lines per section")
    for line in clean:
        if len(line) > MAX_LINE or not _LINE.match(line) or _TAG.match(line):
            raise LyricsError(f"This line cannot be sung: {line[:40]}")
    return clean


def set_section(text: str, section: str, lines: list[str]) -> str:
    """The stored lyrics with one section's lines replaced (added when it has none)."""
    clean = check_lines(lines)
    out = [(t, ls) for t, ls in blocks(text) if t.lower() != section.lower()]
    out.append((section, clean))
    return "\n\n".join((f"[{t}]\n" if t else "") + "\n".join(ls) for t, ls in out)


def ace_lyrics(placed: list[Placed]) -> str:
    """The lyrics in ACE-Step's form: song-part tags in the order of the piece."""
    out: list[str] = []
    for p in placed:
        if p.lines:
            out += [f"[{p.part}]", *p.lines, ""]
        elif p.role in ("intro", "interlude", "outro", "final") or p.role in SINGABLE:
            tag = "[Instrumental]" if p.role in SINGABLE else f"[{p.part}]"
            if not out or out[-1] != tag:
                out += [tag, ""]
    return "\n".join(out).strip()


def stored_lyrics(placed: list[Placed]) -> str:
    """The lyrics as the project keeps them: tagged with the piece's section names."""
    return "\n\n".join(f"[{p.name}]\n" + "\n".join(p.lines) for p in placed if p.lines)


def sung_ranges(placed: list[Placed], lead_in_s: float = 0.4) -> list[tuple[float, float]]:
    """Where the vocal may sound: the sections with lines, merged, with a short lead-in."""
    out: list[tuple[float, float]] = []
    for p in placed:
        if not p.lines:
            continue
        a, b = max(0.0, p.start_s - lead_in_s), p.end_s
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def gate(audio: np.ndarray, rate: int, ranges: list[tuple[float, float]],
         fade_s: float = 0.25, tail_s: float = 1.5) -> np.ndarray:  # fmt: skip
    """Silence (channels, samples) audio outside `ranges`; a held last note may ring `tail_s`."""
    n = audio.shape[-1]
    env = np.zeros(n, np.float32)
    fade = max(1, int(fade_s * rate))
    for a, b in ranges:
        i, j = int(a * rate), min(n, int((b + tail_s) * rate))
        if i >= n:
            continue
        env[i:j] = 1.0
        ramp = np.linspace(0.0, 1.0, min(fade, j - i), dtype=np.float32)
        env[i : i + len(ramp)] = np.minimum(env[i : i + len(ramp)], ramp)
        k = min(n, j + fade)
        env[j:k] = np.maximum(env[j:k], np.linspace(1.0, 0.0, k - j, dtype=np.float32))
    return (audio * env).astype(np.float32)


def _envelope_db(mono: np.ndarray, rate: int, hop_s: float = 0.01) -> np.ndarray:
    hop = max(1, int(hop_s * rate))
    n = len(mono) // hop
    frames = mono[: n * hop].reshape(n, hop).astype(np.float64)
    out: np.ndarray = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
    return out


def phrase_ranges(audio: np.ndarray, rate: int, ranges: list[tuple[float, float]],
                  reach_s: float = 2.5, tail_s: float = 2.5
                  ) -> tuple[list[tuple[float, float]], list[dict[str, Any]]]:  # fmt: skip
    """`ranges` moved to the phrase boundaries of the voice in `audio` (channels, samples).

    The plain gate opens 0.4 s before a sung section and closes 1.5 s after it, wherever the
    voice is: a pickup sung just before the section, or a held last word, was cut in the middle
    (Still Water v2: the chorus phrase began 1.8 beats before its section). Here each edge moves
    to the nearest rest of the voice (at least 80 ms more than 30 dB under its loud level):
    back by up to `reach_s` to where the phrase that crosses the start begins, and forward by
    up to `tail_s` to where the last phrase ends. An edge with no rest within reach stays where
    it was and is reported as cutting a phrase. Returns the new ranges and one row per edge."""
    env = _envelope_db(audio.mean(axis=0), rate)
    if not len(env):
        return ranges, []
    loud = float(np.percentile(env, 95))
    quiet = env < loud - 30
    active = env > loud - 25
    hop = 0.01
    rest = 8  # 80 ms
    run = np.zeros(len(quiet), np.int32)  # length of the quiet run ending at each frame
    for i, q in enumerate(quiet):
        run[i] = run[i - 1] + 1 if q and i else int(q)

    def rest_before(i: int, lo: int) -> int | None:
        for k in range(min(i, len(env) - 1), lo - 1, -1):
            if run[k] >= rest:
                return k + 1
        return None

    def rest_after(i: int, hi: int) -> int | None:
        for k in range(max(0, i), min(hi, len(env) - rest)):
            if quiet[k] and run[k + rest - 1] >= rest:
                return k
        return None

    def at(t: float) -> bool:
        k = int(t / hop)
        lo, hi = max(0, k - 2), min(len(active), k + 3)
        return bool(active[lo:hi].any())

    out: list[tuple[float, float]] = []
    rows: list[dict[str, Any]] = []
    for a, b in ranges:
        start, end = a, b + 1.5  # the plain gate's edges
        row: dict[str, Any] = {"start_s": round(a, 2), "end_s": round(b, 2)}
        if at(start):
            k = rest_before(int(start / hop), max(0, int((a - reach_s) / hop)))
            row["start_in_phrase"] = k is None
            if k is not None:
                start = max(0.0, k * hop - 0.05)
        if at(end):
            k = rest_after(int(b / hop), int((b + tail_s) / hop))
            row["end_in_phrase"] = k is None
            if k is not None:
                end = k * hop + 0.1
        elif (k := rest_after(int(b / hop), int(end / hop))) is not None:
            end = k * hop + 0.1  # close at the first rest after the section, not later
        row["gate_s"] = [round(start, 2), round(end, 2)]
        out.append((start, end))
        rows.append(row)
    merged: list[tuple[float, float]] = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged, rows


def mix_parts(files: list[Path], dst: Path, rate: int, trim_db: float) -> int:
    """Sum the composition's part files (as the project has them) into a stereo backing.

    Returns its length in frames. Parts that are not at the project rate are refused: they
    were all written by the composer at the project rate."""
    frames = 0
    for f in files:
        info = sf.info(f)
        if info.samplerate != rate:
            raise LyricsError("A part of the piece is not at the project's sample rate")
        frames = max(frames, info.frames)
    gain = np.float32(10 ** (trim_db / 20))
    readers = [sf.SoundFile(f) for f in files]
    try:
        with sf.SoundFile(dst, "w", samplerate=rate, channels=2, subtype="FLOAT") as out:
            for start in range(0, frames, 1 << 16):
                n = min(1 << 16, frames - start)
                total = np.zeros((n, 2), np.float32)
                for r in readers:
                    block = r.read(n, dtype="float32", always_2d=True)
                    if block.shape[1] == 1:
                        block = np.repeat(block, 2, axis=1)
                    total[: len(block)] += block[:, :2]
                out.write(total * gain)
    finally:
        for r in readers:
            r.close()
    return frames


def _rms_inside(audio: np.ndarray, rate: int, ranges: list[tuple[float, float]]) -> float:
    parts = [audio[:, int(a * rate) : int(b * rate)] for a, b in ranges]
    parts = [p for p in parts if p.size]
    if not parts:
        return 0.0
    joined = np.concatenate(parts, axis=1)
    return float(np.sqrt(np.mean(joined.astype(np.float64) ** 2)))


# The lead is levelled by loudness (EBU R 128 momentary, where it sings) against the band in
# the same moments, phrase by phrase: an RMS match against the whole sung span left the v3 lead
# 6.3 LU under the band while singing and 7.7-8.9 LU under it in the chorus, where the band
# grows by about 7 LU and the voice did not follow (Phase 4C, docs/V030.md).
# Lead to band while singing. A mixing convention (lead about level with the band), not a
# measurement of the references: none of them comes with its vocal stem. Listening decides.
LEAD_LEVEL_LU = -1.5
BACKING_LEVEL_LU = -12.0
RIDE_MAX_DB = 4.0  # a phrase is moved at most this far from the take's overall level
RIDE_RAMP_S = 0.5  # gain changes inside a phrase (a section edge while singing) are this slow
_SUNG_LU = 12.0  # momentary loudness within this of the voice's integrated loudness = singing


def _phrase_segments(
    times: list[float], active: list[bool], cuts: list[float], gap_s: float = 0.3
) -> list[tuple[int, int]]:
    """Index ranges of sung phrases, also cut at `cuts` (section edges)."""
    step = (times[1] - times[0]) if len(times) > 1 else 0.1
    runs: list[list[int]] = []
    for i, on in enumerate(active):
        if not on:
            continue
        crossed = bool(runs) and any(times[runs[-1][1]] < c <= times[i] for c in cuts)
        if runs and not crossed and (i - runs[-1][1]) * step <= gap_s:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [(a, b) for a, b in runs if (b - a + 1) * step >= 0.4]


def ride(voice: Path, band: Path, level_lu: float, cuts: list[float], frames: int, rate: int
         ) -> tuple[np.ndarray, list[dict[str, Any]]]:  # fmt: skip
    """A gain curve (linear, per frame) that puts each sung phrase of `voice` `level_lu` from
    `band` in momentary loudness, within RIDE_MAX_DB of the take's overall gain. Gains change
    in the rests between phrases, or over RIDE_RAMP_S at a section edge inside a phrase, never
    within a phrase: a fader ride, not a compressor."""
    from xsample.audio import mastering

    a, b = mastering.ebur128(voice), mastering.ebur128(band)
    n = min(len(a["momentary_lufs"]), len(b["momentary_lufs"]))
    lead_m, band_m, times = a["momentary_lufs"][:n], b["momentary_lufs"][:n], a["times_s"][:n]
    lead_i = a["integrated_lufs"]
    if lead_i is None or n == 0:
        raise LyricsError("The model sang (almost) nothing where the lyrics are")
    active = [v > lead_i - _SUNG_LU for v in lead_m]
    segments = _phrase_segments(times, active, cuts)
    rows: list[dict[str, Any]] = []
    for i, j in segments:
        diffs = [lead_m[k] - band_m[k] for k in range(i, j + 1) if active[k]]
        measured = float(np.median(diffs))
        # FFmpeg stamps each 400 ms momentary value at the window's end.
        rows.append({"start_s": round(max(0.0, times[i] - 0.4), 2), "end_s": round(times[j], 2),
                     "lead_minus_band_lu": round(measured, 2),
                     "seconds": round((j - i + 1) * 0.1, 1)})  # fmt: skip
    if not rows:
        overall = level_lu - (lead_i - (b["integrated_lufs"] or lead_i))
        return np.full(frames, 10 ** (overall / 20), np.float32), rows
    weights = np.array([r["seconds"] for r in rows])
    wanted = np.array([level_lu - r["lead_minus_band_lu"] for r in rows])
    overall = float(np.average(wanted, weights=weights))
    applied = np.clip(wanted, overall - RIDE_MAX_DB, overall + RIDE_MAX_DB)
    for r, g in zip(rows, applied, strict=True):
        r["gain_db"] = round(float(g), 2)
    # Piecewise-constant gain per phrase, joined by ramps across the rests between them.
    knots_t: list[float] = []
    knots_g: list[float] = []
    for k, r in enumerate(rows):
        start, end = r["start_s"], r["end_s"]
        if k and start - rows[k - 1]["end_s"] < RIDE_RAMP_S:  # touching: ramp across the edge
            edge = (start + rows[k - 1]["end_s"]) / 2
            knots_t[-1] = edge - RIDE_RAMP_S / 2
            start = edge + RIDE_RAMP_S / 2
        knots_t += [start, max(start, end)]
        knots_g += [float(applied[k])] * 2
    t = np.arange(frames) / rate
    curve_db = np.interp(t, knots_t, knots_g)
    return (10 ** (curve_db / 20)).astype(np.float32), rows


def gate_and_level(raw: Path, backing: Path, dst: Path, ranges: list[tuple[float, float]],
                   level_lu: float, edges_report: list[dict[str, Any]] | None = None,
                   ride_report: list[dict[str, Any]] | None = None,
                   section_edges: list[float] | None = None, *,
                   strict_edges: bool = False) -> Path:  # fmt: skip
    """The vocal silenced outside `ranges`, each phrase ridden to `level_lu` from the backing
    in loudness (`ride`), its peak never above `PEAK` (the composer's band peaks at -3 dBFS:
    the two together must not clip). Whole-file reads: a song is minutes long."""
    audio, rate = sf.read(raw, dtype="float32", always_2d=True)
    back_rate = sf.info(str(backing)).samplerate
    if back_rate != rate:
        raise LyricsError("The backing and the vocal have different sample rates")
    if strict_edges:
        # gate() closes over 80 ms after the end marker. Keep that fade inside the window.
        edges = [(a, max(a, b - 0.08)) for a, b in ranges if b - a > 0.08]
        rows: list[dict[str, Any]] = []
    else:
        edges, rows = phrase_ranges(audio.T, rate, ranges)
    if edges_report is not None:
        edges_report.extend(rows)
    # The edges sit on the voice's rests now: short fades, no extra tail.
    gated = gate(audio.T, rate, edges, fade_s=0.08, tail_s=0.0)
    if _rms_inside(gated, rate, ranges) < 1e-5:
        raise LyricsError("The model sang (almost) nothing where the lyrics are")
    unlevelled = dst.with_name(dst.stem + ".unlevelled.wav")
    sf.write(unlevelled, gated.T, rate, subtype="FLOAT")
    try:
        cuts = sorted({edge for pair in ranges for edge in pair} | set(section_edges or ()))
        curve, segments = ride(unlevelled, backing, level_lu, cuts, gated.shape[1], rate)
    finally:
        unlevelled.unlink(missing_ok=True)
    out = gated * curve
    peak = float(np.abs(out).max())
    scale = PEAK / peak if peak > PEAK else 1.0
    if ride_report is not None:
        trim = 20 * float(np.log10(scale))
        ride_report.extend(
            {**s, "gain_db": round(s.get("gain_db", 0.0) + trim, 2)} for s in segments
        )
    sf.write(dst, (out * np.float32(scale)).T, rate, subtype="FLOAT")
    return dst


def caption(kind: str, voice: str, style: str, bpm: float, key: str, prompt: str) -> str:
    who = {"female": "female", "male": "male"}.get(voice, "")
    if kind == "backing":
        text = f"soft {who} background vocal harmonies, layered, airy, subtle".replace("  ", " ")
    else:
        text = f"{who} lead vocal, expressive singing voice, clear diction, in tune".strip()
    words = {"ballad": "ballad", "pop": "pop", "jazz": "jazz", "ambient": "ambient"}
    text += f", {words.get(style, style)}, {round(bpm)} bpm, {key}"
    return text + (f", {prompt}" if prompt else "")


# --- measurements (no judgement of the sound) -----------------------------------------------
def yin(
    x: np.ndarray,
    rate: int,
    fmin: float = 80.0,
    fmax: float = 1000.0,
    hop_s: float = 0.01,
    frame_s: float = 0.04,
    threshold: float = 0.15,
) -> np.ndarray:
    """Fundamental frequency per hop, 0 where unvoiced (de Cheveigné and Kawahara's YIN)."""
    frame, hop = int(frame_s * rate), int(hop_s * rate)
    lag_max, lag_min = int(rate / fmin), int(rate / fmax)
    win = frame + lag_max
    n = 1 + max(0, (len(x) - win) // hop)
    out = np.zeros(n)
    lags = np.arange(lag_max + 1)
    for i in range(n):
        seg = x[i * hop : i * hop + win].astype(np.float64)
        if len(seg) < win or np.sqrt(np.mean(seg[:frame] ** 2)) < 1e-3:
            continue
        # r(tau) = sum over the first `frame` samples of x[j] * x[j + tau]
        head = np.fft.rfft(seg[:frame], 2 * win)
        acf = np.fft.irfft(np.conj(head) * np.fft.rfft(seg, 2 * win))[: lag_max + 1]
        energy = np.concatenate([[0.0], np.cumsum(seg**2)])
        d = energy[frame] + (energy[lags + frame] - energy[lags]) - 2 * acf
        d[0] = 0.0
        cmnd = d * lags / np.maximum(np.cumsum(d), 1e-12)
        cmnd[0] = 1.0
        below = np.where(cmnd[lag_min:] < threshold)[0]
        if not len(below):
            continue
        t = int(below[0] + lag_min)
        while t + 1 <= lag_max and cmnd[t + 1] < cmnd[t]:
            t += 1
        shift = 0.0
        if 0 < t < lag_max:
            a, b, c = cmnd[t - 1], cmnd[t], cmnd[t + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom else 0.0
        out[i] = rate / (t + shift)
    return out


def resample(x: np.ndarray, rate: int, to: int) -> np.ndarray:
    """Band-limited resampling by FFT (for measuring a clip of a few minutes)."""
    n = round(len(x) * to / rate)
    spec = np.fft.rfft(x)
    keep = n // 2 + 1
    spec = spec[:keep] if keep <= len(spec) else np.pad(spec, (0, keep - len(spec)))
    return np.fft.irfft(spec, n) * (n / len(x))


def retry_reason(m: dict[str, Any], voice: str) -> str | None:
    """Why a take is worth singing again with another seed, or None.

    The rules come from measurements (docs/V030.md): sections with lyrics left (almost) unsung,
    a median sung pitch outside the asked voice's usual range (pitch does not decide a voice's
    gender; it is the measurable part of "female" or "male"), and (Phase 4B) singing through
    the instrumental introduction."""
    rows = m.get("sections", [])
    sung = [s["voiced_fraction"] for s in rows if s["lines"]]
    if sung and min(sung) < UNSUNG:
        return f"a section with lyrics was almost unsung (voice {min(sung):.0%} of the time)"
    first = next((i for i, s in enumerate(rows) if s["lines"]), 0)
    before = [s["voiced_fraction"] for s in rows[:first]]
    if before and max(before) > EARLY:
        return f"the voice sang through the introduction ({max(before):.0%} of it)"
    median = m.get("median_midi")
    if median is not None:
        low, high = REGISTER.get(voice, (0, 127))
        if not low <= median <= high:
            return f"the {voice} voice sang around {m['median_note']}, outside its usual range"
    return None


def measure(audio: np.ndarray, rate: int, tonic: int, mode: str,
            placed: list[Placed]) -> dict[str, Any]:  # fmt: skip
    """Pitch and placement of a vocal stem (channels, samples): numbers, not a verdict."""
    mono = audio.mean(axis=0)
    x = resample(mono, rate, 16000)
    f0 = yin(x, 16000)
    hop = 0.01
    voiced = f0 > 0
    t = np.arange(len(f0)) * hop
    out: dict[str, Any] = {"voiced_fraction": round(float(voiced.mean()), 3) if len(f0) else 0}
    if voiced.sum() >= 10:
        midi = 69 + 12 * np.log2(f0[voiced] / 440.0)
        cents = 100 * (midi - np.round(midi))
        pcs = np.round(midi).astype(int) % 12
        full = np.full(len(f0), np.nan)
        full[voiced] = midi
        w = int(0.06 / hop)
        held = sum(
            1 for i in np.where(voiced)[0]
            if np.all(np.isfinite(seg := full[max(0, i - w) : i + w + 1])) and np.ptp(seg) < 0.5
        )  # fmt: skip
        median = int(np.round(np.median(midi)))
        out.update({
            "median_abs_cents_from_semitone": round(float(np.median(np.abs(cents))), 1),
            "in_key_fraction": round(float(np.isin((pcs - tonic) % 12, SCALE[mode]).mean()), 3),
            "held_note_fraction": round(held / int(voiced.sum()), 3),
            "range_semitones": round(float(np.percentile(midi, 95) - np.percentile(midi, 5)), 1),
            "median_note": f"{NAMES[median % 12]}{median // 12 - 1}",
            "median_midi": median,
        })  # fmt: skip
    rows = []
    for p in placed:
        inside = (t >= p.start_s) & (t < p.end_s)
        rows.append({
            "section": p.name, "lines": len(p.lines),
            "voiced_fraction": round(float(voiced[inside].mean()), 3) if inside.any() else 0.0,
        })  # fmt: skip
    out["sections"] = rows
    return out
