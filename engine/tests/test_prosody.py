from pathlib import Path

from xsample.generation import prosody


def test_rhyme_stress_tags_and_unknowns() -> None:
    phones = {
        "day": prosody.Sound(1, "EY1"),
        "play": prosody.Sound(1, "EY1"),
        "now": prosody.Sound(1, "AW1"),
        "don't": prosody.Sound(1, "OW1 N T"),
    }
    rows = prosody.scan("[Verse]\nDon\u2019t play!\nDay\nUnknown now\nUnknown", phones)
    assert [r.rhyme for r in rows] == ["A", "A", "B", None]
    assert [r.syllables for r in rows] == [2, 1, None, None]


def test_unverified_dictionary_is_ignored(tmp_path: Path) -> None:
    bad = tmp_path / "cmudict.dict"
    bad.write_text("day D EY1")
    assert prosody.dictionary(bad, 1) == {}
