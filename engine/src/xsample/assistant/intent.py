"""Plain-language requests for generation, turned into structured generation requests.

This is a deterministic parser, not a language model, and it says so. It recognises what the
installed generation engines can do (add an instrument, sing lyrics, write lyrics, transform
the style, make new music, set fidelity) and returns the request the UI would otherwise build
from its form. Nothing is executed here; the user sees the request and starts it.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel

INTERPRETER = "deterministic intent parser (no language model)"

_INSTRUMENTS: tuple[tuple[str, str], ...] = (
    (r"pianos?|keys|keyboard", "piano"),
    (r"violins?|fiddle", "violin"),
    (r"cellos?", "cello"),
    (r"flutes?", "flute"),
    (r"strings?|orchestra(?:l)?", "strings"),
    (r"bass(?:line| line| guitar)?", "bass"),
    (r"guitars?", "guitar"),
    (r"synth(?:esi[sz]er)?s?|pads?", "synth"),
    (r"drums?|percussion|beat", "drums"),
)
_MAKE = r"(?:add|generate|create|make|compose|write|put|give me|play|record|lay down)"
_VOCAL = r"vocals?|voice|singing|singer|sing|sung|choir"
_HARMONY = r"harmon(?:y|ies)"  # vocal harmonies, unless an instrument is named
_BACKING = r"background|backing|harmon(?:y|ies)|choir|oohs|aahs"
_CHANGE = r"(?:turn|make|convert|transform|change|rework|reimagine|restyle)"
_FILLER = re.compile(
    r"^(?:please\s+)?(?:can you\s+|could you\s+)?|\b(?:this|the|my)\s+(?:recording|sample|song|"
    r"track|audio|arrangement)\b|\bto (?:this|the) (?:recording|sample|song|track)\b",
    re.IGNORECASE,
)


class Intent(BaseModel):
    interpreter: str = INTERPRETER
    kind: Literal["generation", "lyrics", "fidelity", "none"]
    # Fields of a generation request (task, engine, instrument, vocal_kind, prompt, duration_s);
    # the UI adds the selected recording, the project's lyrics and the fidelity.
    request: dict[str, Any] | None = None
    lyrics_prompt: str | None = None
    fidelity: float | None = None
    needs_source: bool = False
    needs_lyrics: bool = False
    summary: str = ""
    reason: str | None = None  # why nothing can be done, when kind is "none"


# "at 60% fidelity", "with fidelity 60%": said about the request, not part of the sound.
_FIDELITY_WORDS = re.compile(
    r"(?:(?:\bat|\bwith|\band|,)\s+)?(?:fidelity\s*(?:to|at|of|=|:)?\s*\d{1,3}\s*%?"
    r"|\d{1,3}\s*%\s*fidelity)",
    re.IGNORECASE,
)


def _fidelity(text: str) -> float | None:
    m = re.search(r"fidelity\s*(?:to|at|of|=|:)?\s*(\d{1,3})\s*%?", text) or re.search(
        r"(\d{1,3})\s*%\s*fidelity", text
    )
    if not m:
        return None
    return max(10, min(100, int(m.group(1)))) / 100.0


def _duration(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)[\s-]*(seconds?|secs?|s|minutes?|mins?)\b", text)
    if not m:
        return None
    value = float(m.group(1)) * (60.0 if m.group(2).startswith("min") else 1.0)
    return max(5.0, min(480.0, value))


def _describe(text: str) -> str:
    """The request without its command words: what is left describes the sound."""
    cleaned = _FIDELITY_WORDS.sub("", text)
    cleaned = re.sub(rf"^\s*(?:please\s+)?{_MAKE}\s+(?:an?\s+|some\s+)?", "", cleaned, flags=re.I)
    cleaned = _FILLER.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" .,;:")


def interpret(text: str) -> Intent:
    fidelity = _fidelity(text.lower())
    # The fidelity phrase is taken out once, so it never ends up inside a prompt.
    raw = re.sub(r"\s+", " ", _FIDELITY_WORDS.sub("", text)).strip() if fidelity else text.strip()
    low = raw.lower()

    if re.search(r"\b(separate|isolate|extract|split)\b.*\b(stems?|vocals?|drums?|bass)\b", low):
        return Intent(
            kind="none",
            reason="Stem separation is not available: no separation model with cleared rights "
            "is installed (see the Sample page).",
        )
    if re.search(r"\b(replace|swap|remove)\b.*\b(vocals?|voice|singer|lyrics)\b", low) or (
        re.search(r"\bkeep\b.*\binstrumental\b", low)
    ):
        return Intent(
            kind="none",
            reason="Replacing the vocal while keeping the instrumental needs stem separation, "
            "which is blocked on model licensing. What works: add a new vocal stem over the "
            "recording, or transform the whole recording with new lyrics.",
        )
    if re.search(rf"\b{_MAKE}\b.*\blyrics\b", low) and not re.search(
        r"\b(sing|singing|voice)\b", low
    ):
        return Intent(
            kind="lyrics",
            lyrics_prompt=_describe(raw) or raw,
            fidelity=fidelity,
            summary="Write lyrics with ACE-Step's language model",
        )
    # Mixing requests ("make the piano track louder") belong to the editing commands.
    if re.search(r"\b(gain|volume|louder|quieter|softer|mute|unmute|solo|pan)\b", low):
        return Intent(kind="none", reason="not a generation request")
    instrument_named = any(re.search(rf"\b(?:{pat})\b", low) for pat, _ in _INSTRUMENTS)
    vocal_named = re.search(rf"\b(?:{_VOCAL})\b", low) or (
        re.search(rf"\b(?:{_HARMONY})\b", low) and not instrument_named
    )
    if vocal_named and re.search(rf"\b{_MAKE}\b|\bsing\b", low):
        backing = bool(re.search(rf"\b(?:{_BACKING})\b", low))
        prompt = re.sub(
            r"\b(performing|singing|with) these lyrics\b", "", _describe(raw), flags=re.I
        )
        return Intent(
            kind="generation",
            request={
                "task": "vocals",
                "vocal_kind": "backing" if backing else "lead",
                "prompt": prompt.strip(" .,"),
            },
            fidelity=fidelity,
            needs_source=True,
            needs_lyrics=True,
            summary=("Sing background vocals" if backing else "Sing a lead vocal")
            + " over the recording with ACE-Step, as a new track",
        )
    if re.search(rf"\b{_MAKE}\b", low):
        for pattern, instrument in _INSTRUMENTS:
            if re.search(rf"\b(?:{pattern})\b", low) and not re.search(
                r"\b(song|music|composition|instrumental|soundtrack)\b", low
            ):
                arranged = bool(re.search(r"\b(arranger|midi|notes|soundfont)\b", low))
                return Intent(
                    kind="generation",
                    request={
                        "task": "instrument",
                        "instrument": instrument,
                        "engine": "arranger" if arranged else "acestep",
                        "prompt": "" if arranged else _describe(raw),
                    },
                    fidelity=fidelity,
                    needs_source=True,
                    summary=f"Add {instrument} to the recording as a new track "
                    f"({'arranger' if arranged else 'ACE-Step'})",
                )
    m = re.search(
        rf"\b{_CHANGE}\b.*?\b(?:into|in to|to|sound(?:s)? like|sound|more|as)\b\s+(.+)$", raw, re.I
    ) or re.search(
        r"\bmake\s+(?:this|the|it|my)(?:\s+(?:recording|sample|song|track|audio))?\s+"
        r"(?:sound\s+)?(?:more\s+)?(.+)$",
        raw,
        re.I,
    )
    if m and not re.search(r"\b(gain|volume|louder|quieter|db|mute|solo)\b", low):
        style = m.group(1).strip(" .,")
        style = re.sub(r"^(?:an?\s+)", "", style, flags=re.I)
        if style:
            return Intent(
                kind="generation",
                request={"task": "transform", "prompt": style},
                fidelity=fidelity,
                needs_source=True,
                summary=f"Transform the recording into: {style} (ACE-Step)",
            )
    if re.search(
        rf"\b{_MAKE}\b.*\b(music|song|track|composition|instrumental|beat|piece|score)\b", low
    ):
        return Intent(
            kind="generation",
            request={
                "task": "music",
                "prompt": _describe(raw) or raw,
                "duration_s": _duration(low) or 30.0,
            },
            fidelity=fidelity,
            summary="Generate new music from the description (ACE-Step)",
        )
    if fidelity is not None:
        return Intent(kind="fidelity", fidelity=fidelity, summary=f"Set fidelity to {fidelity:.0%}")
    return Intent(kind="none", reason="not a generation request")
