"""English lyric diagnostics using optional CMUdict pronunciations, without a model."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


class Sound(NamedTuple):
    syllables: int
    rhyme: str


class Line(BaseModel):
    ending: str
    syllables: int | None
    rhyme: str | None


@lru_cache(maxsize=1)
def dictionary(path: Path, stamp: int) -> dict[str, Sound]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        return {}
    sounds = {}
    for row in data.decode("utf8").splitlines():
        tokens = row.partition("#")[0].split()
        if len(tokens) < 2 or "(" in tokens[0]:
            continue
        word, *phones = tokens
        vowels = [i for i, p in enumerate(phones) if p[-1].isdigit()]
        stressed = [i for i in vowels if phones[i][-1] in "12"]
        if vowels:
            sounds[word] = Sound(len(vowels), " ".join(phones[(stressed or vowels)[-1] :]))
    return sounds


def scan(text: str, sounds: dict[str, Sound]) -> list[Line]:
    rows = []
    groups: dict[str, str] = {}
    for raw in text.splitlines():
        line = re.sub(r"\[[^\]]*\]", "", raw).lower().replace("\u2019", "'")
        words = WORD.findall(line)
        if not words:
            continue
        total = sum(sounds[w].syllables for w in words) if all(w in sounds for w in words) else None
        end = sounds.get(words[-1])
        group = None
        if end:
            index = len(groups)
            group = groups.setdefault(end.rhyme, chr(65 + index) if index < 26 else str(index + 1))
        rows.append(Line(ending=words[-1], syllables=total, rhyme=group))
    return rows
