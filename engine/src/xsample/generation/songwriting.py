"""Songwriting directions for lyrics (Phase 4B): optional, one of them Christian worship.

A direction is a set of words handed to whoever writes the lyrics (the ACE-Step language model
in Create, the assistant's model, or the user) and to the singer's caption. It does not change
what X-Sample can make: every other genre and theme stays available, and "none" is the default.

The worship direction writes *original* lyrics inspired by a passage. The passage notes below
are summaries of each psalm's themes and images in this project's own words, not a translation.
Lyrics are checked for well-known Scripture wording (`scripture_check`): a line that uses it is
labelled as quoting Scripture, so original lines and quotations are never confused. Short common
phrases ("the Lord is my shepherd") read the same in most translations; anything longer than a
phrase from a modern copyrighted translation needs its publisher's permission and is not
written here.
"""

from __future__ import annotations

import re
from typing import Any

DIRECTIONS = {"none": "No particular direction", "worship": "Christian / Worship / Psalm-inspired"}

# Worship styles: the label, the composer style, a tempo range and the singer's caption words.
WORSHIP_STYLES: dict[str, dict[str, Any]] = {
    "worship": {"label": "Worship", "style": "ballad", "bpm": (68, 80),
                "caption": "contemporary worship, heartfelt, congregational"},
    "ccm": {"label": "Contemporary Christian", "style": "pop", "bpm": (84, 104),
            "caption": "contemporary Christian pop, warm and hopeful"},
    "gospel": {"label": "Gospel", "style": "ballad", "bpm": (66, 84),
               "caption": "gospel, soulful, rich and expressive"},
    "psalm_ballad": {"label": "Psalm-inspired ballad", "style": "ballad", "bpm": (64, 76),
                     "caption": "gentle psalm ballad, reverent and tender"},
    "christian_rnb": {"label": "Christian R&B", "style": "ballad", "bpm": (70, 82),
                      "caption": "Christian R&B, smooth and soulful, intimate"},
    "acoustic_worship": {"label": "Acoustic worship", "style": "pop", "bpm": (70, 88),
                         "caption": "acoustic worship, simple and sincere"},
    "cinematic_worship": {"label": "Cinematic worship", "style": "ballad", "bpm": (62, 76),
                          "caption": "cinematic worship, spacious and building"},
}  # fmt: skip

# Passage -> (theme, images to draw on), in this project's own words (no translation quoted).
PASSAGES: dict[str, dict[str, str]] = {
    "Psalm 71": {
        "theme": "lifelong trust, renewed hope and passing faith to the next generation",
        "images": "a rock of refuge, care from birth to gray hair, singing hope to children",
    },
    "Psalm 23": {
        "theme": "God's guidance and care",
        "images": "a shepherd who leads and provides, rest by quiet water, being restored, "
        "walking through a dark valley without fear, a table prepared, goodness and kindness "
        "that follow, a home with God",
    },
    "Psalm 46": {
        "theme": "God as refuge and strength",
        "images": "a refuge in trouble, the earth shaking and seas roaring while God stays "
        "steady, a river that gladdens, being still and knowing God",
    },
    "Psalm 91": {
        "theme": "protection and trust",
        "images": "a shelter and a shadow to rest in, wings that cover, not fearing the terror "
        "of the night, God answering the one who calls",
    },
    "Psalm 100": {
        "theme": "thanksgiving and praise",
        "images": "a joyful shout, coming before God with singing, being His people, entering "
        "with thanks, love and faithfulness through every generation",
    },
    "Psalm 121": {
        "theme": "help and faithfulness",
        "images": "looking up to the hills, help that comes from the Maker of heaven and earth, "
        "a keeper who never sleeps, going out and coming in kept safe",
    },
    "Psalm 139": {
        "theme": "God's presence and knowledge",
        "images": "being searched and known, nowhere beyond God's presence, darkness not dark "
        "to Him, being made with care, God's thoughts beyond counting",
    },
}

# Wording that appears (nearly) the same in most English translations of these psalms. A line
# that contains one is a quotation of Scripture, not an original line.
SCRIPTURE_PHRASES: dict[str, str] = {
    "the lord is my shepherd": "Psalm 23:1", "i shall not want": "Psalm 23:1",
    "green pastures": "Psalm 23:2", "beside the still waters": "Psalm 23:2",
    "he restoreth my soul": "Psalm 23:3", "he restores my soul": "Psalm 23:3",
    "paths of righteousness": "Psalm 23:3", "valley of the shadow of death": "Psalm 23:4",
    "i will fear no evil": "Psalm 23:4", "thy rod and thy staff": "Psalm 23:4",
    "your rod and your staff": "Psalm 23:4", "my cup runneth over": "Psalm 23:5",
    "my cup overflows": "Psalm 23:5", "goodness and mercy": "Psalm 23:6",
    "dwell in the house of the lord": "Psalm 23:6",
    "refuge and strength": "Psalm 46:1", "a very present help": "Psalm 46:1",
    "be still and know that i am god": "Psalm 46:10",
    "dwelleth in the secret place": "Psalm 91:1", "under the shadow of the almighty": "Psalm 91:1",
    "my refuge and my fortress": "Psalm 91:2", "under his wings": "Psalm 91:4",
    "terror by night": "Psalm 91:5", "make a joyful noise": "Psalm 100:1",
    "enter into his gates with thanksgiving": "Psalm 100:4",
    "enter his gates with thanksgiving": "Psalm 100:4",
    "into his courts with praise": "Psalm 100:4",
    "i will lift up mine eyes unto the hills": "Psalm 121:1",
    "i lift up my eyes to the hills": "Psalm 121:1",
    "my help cometh from the lord": "Psalm 121:2",
    "my help comes from the lord": "Psalm 121:2", "maker of heaven and earth": "Psalm 121:2",
    "shall neither slumber nor sleep": "Psalm 121:4", "search me o god": "Psalm 139:23",
    "fearfully and wonderfully made": "Psalm 139:14", "thou hast searched me": "Psalm 139:1",
    "you have searched me": "Psalm 139:1", "wings of the morning": "Psalm 139:9",
}  # fmt: skip


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("’", "'")).split())  # noqa: RUF001


def scripture_check(lyrics: str) -> dict[str, Any]:
    """Which lines quote well-known Scripture wording, and a label for the lyrics."""
    quoted = []
    for raw in lyrics.splitlines():
        line = raw.strip()
        if not line or line.startswith("["):
            continue
        n = _norm(line)
        refs = sorted({ref for phrase, ref in SCRIPTURE_PHRASES.items()
                       if re.search(rf"\b{re.escape(phrase)}\b", n)})  # fmt: skip
        if refs:
            quoted.append({"line": line, "quotes": refs})
    return {
        "quoted_lines": quoted,
        "label": "contains Scripture quotations (marked)" if quoted else "original lyrics",
    }


def lyric_prompt(
    *,
    style: str = "worship",
    passage: str = "",
    theme: str = "",
    mood: str = "",
    language: str = "en",
    vocal_style: str = "",
    instruments: str = "",
    sections: str = "a verse and a chorus",
) -> str:
    """The description handed to the lyric writer for the worship direction."""
    if style not in WORSHIP_STYLES:
        raise ValueError(f"Unknown worship style '{style}'")
    info = PASSAGES.get(passage.strip())
    parts = [f"An original {WORSHIP_STYLES[style]['label'].lower()} song"]
    if passage.strip():
        parts.append(f"inspired by {passage.strip()}")
    text = " ".join(parts) + "."
    if info:
        text += f" Theme: {info['theme']}. Images to draw on: {info['images']}."
    if theme.strip():
        text += f" Focus: {theme.strip()}."
    if mood.strip():
        text += f" Mood: {mood.strip()}."
    if vocal_style.strip():
        text += f" Voice: {vocal_style.strip()}."
    if instruments.strip():
        text += f" Instruments: {instruments.strip()}."
    text += (
        f" Write {sections} in {language_name(language)}, with natural rhyme and singable lines "
        "of six to nine syllables. Use fresh, concrete images and a clear message; avoid "
        "generic or repeated religious phrases. Do not quote a Bible translation: write new "
        "lines that carry the passage's meaning."
    )
    return text


def caption_words(style: str) -> str:
    return str(WORSHIP_STYLES[style]["caption"]) if style in WORSHIP_STYLES else ""


_LANGS = {"en": "English", "pt": "Portuguese", "es": "Spanish", "fr": "French", "de": "German",
          "it": "Italian"}  # fmt: skip


def language_name(code: str) -> str:
    return _LANGS.get(code, code)
