"""Stem vocabulary. Open on purpose: a new instrument stem needs no code change.

Names are validated so they are safe in file names, manifests and the API.
"""

from __future__ import annotations

import re

STEM_NAME = re.compile(r"^[a-z][a-z0-9_]{1,31}$")

# Order used by the UI and by reports; any other valid name sorts after these.
WELL_KNOWN: tuple[str, ...] = (
    "vocals",
    "lead_vocals",
    "backing_vocals",
    "instrumental",
    "drums",
    "bass",
    "guitar",
    "piano",
    "other",
)

# How stems relate, for consistency checks and for "keep / remove" requests.
# vocals ~ lead_vocals + backing_vocals; instrumental ~ everything except vocals.
COMPOSED_OF: dict[str, tuple[str, ...]] = {"vocals": ("lead_vocals", "backing_vocals")}


def validate_stem_name(name: str) -> str:
    if not STEM_NAME.fullmatch(name):
        raise ValueError(f"invalid stem name: {name!r}")
    return name


def sort_key(name: str) -> tuple[int, str]:
    return (WELL_KNOWN.index(name) if name in WELL_KNOWN else len(WELL_KNOWN), name)
