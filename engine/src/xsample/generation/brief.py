"""Reading a musical description: genre, mood, tempo, key, length, instruments, engine.

This is a keyword reader, not a language model: it recognises the words listed here and
nothing else, and `understood` tells the user exactly what it took from the text. Everything
it returns can be overridden by the explicit fields of the request.
"""

from __future__ import annotations

import re
import zlib
from typing import Any

from xsample.generation import composer

_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "half": 0.5}  # fmt: skip
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(_NUMBERS) + r")"
# word in the text -> instrument of the composer
_INSTRUMENTS: tuple[tuple[str, str], ...] = (
    (r"piano|keys\b|keyboard", "piano"), (r"violin|fiddle", "violin"), (r"cello", "cello"),
    (r"flute", "flute"), (r"strings?\b|orchestra", "strings"), (r"guitar", "guitar"),
    (r"synth|pad\b", "synth"), (r"bass", "bass"), (r"drum|percussion|\bbeats?\b|groove", "drums"),
)  # fmt: skip
_UNSUPPORTED = r"\b(sax\w*|trumpet|trombone|brass|horns?|organ|harp|choir|clarinet|oboe|accordion|banjo|ukulele|harmonica|808s?)\b"  # noqa: E501
# (pattern, label shown, style of the composer)
_GENRES: tuple[tuple[str, str, str], ...] = (
    (r"r\s*&\s*b|rnb|r'n'b", "R&B", "ballad"), (r"soul", "soul", "ballad"),
    (r"cinematic|film|soundtrack|score\b", "cinematic", "ballad"),
    (r"orchestral|classical", "orchestral", "ballad"), (r"ballad", "ballad", "ballad"),
    (r"jazz|swing\b|bossa", "jazz", "jazz"), (r"blues", "blues", "jazz"),
    (r"ambient|meditat|lo-?fi|chill", "ambient", "ambient"),
    (r"\bpop\b", "pop", "pop"), (r"rock", "rock", "pop"), (r"folk|country", "folk", "pop"),
    (r"acoustic", "acoustic", "pop"),
)  # fmt: skip
_MINOR = ("emotional", "sad", "melanchol", "dark", "moody", "nostalgic", "lonely", "dramatic",
          "bittersweet", "haunting", "mysterious", "tense", "epic")  # fmt: skip
_MAJOR = ("happy", "bright", "uplifting", "joyful", "hopeful", "cheerful", "sunny", "playful",
          "optimistic", "peaceful")  # fmt: skip
_MOODS = (*_MINOR, *_MAJOR, "calm", "gentle", "warm", "romantic", "dreamy", "tender", "intimate",
          "soft", "energetic", "relaxed")  # fmt: skip
_DEFAULTS: dict[str, dict[str, Any]] = {
    "ballad": {"bpm": 76.0, "mode": "minor", "instruments": ("piano", "violin", "bass", "drums")},
    "pop": {"bpm": 100.0, "mode": "major", "instruments": ("piano", "guitar", "bass", "drums")},
    "jazz": {"bpm": 116.0, "mode": "minor", "instruments": ("piano", "bass", "drums")},
    "ambient": {"bpm": 66.0, "mode": "major", "instruments": ("piano", "strings", "synth")},
}
_TONICS = {"minor": (2, 9, 4, 7, 0, 11), "major": (0, 7, 2, 5, 9, 10)}
_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_key(text: str) -> tuple[int, str] | None:
    """'D minor', 'Bb major', 'F#m', 'in A' -> (pitch class, mode)."""
    m = re.search(r"(?<![A-Za-z])([A-G])(#|b|♯|♭)?\s*(major|minor|maj|min|m)?(?![A-Za-z])",
                  text.strip())  # fmt: skip
    if m is None:
        return None
    tonic = (_PCS[m.group(1)] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2) or "", 0)) % 12
    mode = "minor" if (m.group(3) or "major") in ("minor", "min", "m") else "major"
    return tonic, mode


def _number(word: str) -> float:
    return float(_NUMBERS[word]) if word in _NUMBERS else float(word)


def _duration(text: str) -> float | None:
    m = re.search(r"\b(\d+):([0-5]\d)\b", text)
    if m:
        return int(m.group(1)) * 60.0 + int(m.group(2))
    seconds, found = 0.0, False
    m = re.search(_NUM + r"(?:\s+and\s+a\s+half)?[\s-]*(?:minutes?|mins?)\b", text)
    if m:
        seconds += _number(m.group(1)) * 60 + (30 if "half" in m.group(0)[len(m.group(1)) :] else 0)
        found = True
    m = re.search(_NUM + r"[\s-]*(?:seconds?|secs?)\b", text)
    if m:
        seconds += _number(m.group(1))
        found = True
    return seconds if found else None


def interpret(text: str) -> dict[str, Any]:
    """What a description asks for. Fields the text does not mention come from the style's
    defaults and are listed in `assumed`."""
    low = text.lower()
    understood: list[str] = []
    assumed: list[str] = []

    genres = [(label, style) for pattern, label, style in _GENRES if re.search(pattern, low)]
    style = genres[0][1] if genres else "ballad"
    genre = " / ".join(dict.fromkeys(label for label, _ in genres))
    if genres:
        understood.append(f"genre {genre}")
    else:
        assumed.append("no genre recognised: written as a ballad")
    moods = [w for w in _MOODS if w in low]
    if moods:
        understood.append("mood " + ", ".join(moods))
    defaults = _DEFAULTS[style]

    m = re.search(r"(\d{2,3})\s*bpm", low)
    bpm = float(m.group(1)) if m else None
    if bpm is not None and 40 <= bpm <= 200:
        understood.append(f"{bpm:g} bpm")
    else:
        bpm = float(defaults["bpm"])
        if any(w in low for w in ("slow", "gentle", "calm")) and style != "ballad":
            bpm -= 14
        if any(w in low for w in ("fast", "energetic", "upbeat", "driving")):
            bpm += 20
        assumed.append(f"tempo {bpm:g} bpm")

    key = None
    m_key = re.search(r"\b(?:in|key of|key:?)\s+([a-g](?:#|b| sharp| flat)?\s*(?:major|minor)?)\b",
                      low) or re.search(r"\b([a-g](?:#|b)?\s*(?:major|minor))\b", low)  # fmt: skip
    if m_key:
        raw = m_key.group(1).replace(" sharp", "#").replace(" flat", "b")
        key = parse_key(raw[0].upper() + raw[1:])
        if key and not re.search(r"major|minor", raw):
            key = None  # "in a gentle way" is not a key
    if key is not None:
        tonic, mode = key
        understood.append(f"key {composer.KEY_NAMES[tonic]} {mode}")
    else:
        mode = str(defaults["mode"])
        if any(w in low for w in _MAJOR) and not any(w in low for w in _MINOR):
            mode = "major"
        elif any(w in low for w in _MINOR):
            mode = "minor"
        # The same description always gets the same key; different descriptions vary.
        tonic = _TONICS[mode][zlib.crc32(low.encode("utf-8")) % len(_TONICS[mode])]
        assumed.append(f"key {composer.KEY_NAMES[tonic]} {mode}")

    duration = _duration(low)
    if duration is not None:
        understood.append(f"length {duration:g} s")
    else:
        duration = 120.0
        assumed.append("length 2 minutes")
    duration = max(composer.MIN_SECONDS, min(composer.MAX_SECONDS, duration))

    excluded = set()
    for pattern, slug in _INSTRUMENTS:
        if re.search(rf"\b(?:no|without)\s+(?:\w+\s+)?(?:{pattern})", low):
            excluded.add(slug)
    instruments = [slug for pattern, slug in _INSTRUMENTS
                   if re.search(pattern, low) and slug not in excluded]  # fmt: skip
    instruments = list(dict.fromkeys(instruments))
    if instruments:
        understood.append("instruments " + ", ".join(instruments))
    else:
        instruments = [i for i in defaults["instruments"] if i not in excluded]
        assumed.append("instruments " + ", ".join(instruments))
    unsupported = sorted(set(re.findall(_UNSUPPORTED, low)))

    instrumental = bool(re.search(r"instrumental|no\s+vocals?|without\s+(?:vocals?|singing)", low))
    vocals = not instrumental and bool(re.search(r"vocal|sing|sung|lyric|voice|rap\b", low))

    if vocals:
        engine, why = (
            "acestep",
            ("the description asks for singing, which Structured Composition cannot write"),
        )
    elif unsupported:
        engine, why = (
            "acestep",
            ("Structured Composition has no " + ", ".join(unsupported) + " instrument"),
        )
    else:
        engine, why = (
            "composer",
            ("every instrument gets its own editable track and the notes are known"),
        )
    return {
        "genre": genre,
        "style": style,
        "mood": ", ".join(moods),
        "bpm": bpm,
        "tonic": tonic,
        "mode": mode,
        "key": f"{composer.KEY_NAMES[tonic]} {mode}",
        "duration_s": duration,
        "instruments": instruments,
        "unsupported_instruments": unsupported,
        "vocals": vocals,
        "recommended_engine": engine,
        "recommended_because": why,
        "understood": understood,
        "assumed": assumed,
    }
