"""Conservative accompaniment margins, measured in the source timeline."""

from itertools import pairwise
from statistics import median

from pydantic import BaseModel

from xsample.analysis.schema import AnalysisResult


class Window(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    evidence: str


def estimate(result: AnalysisResult, duration_s: float | None = None) -> Window | None:
    rate = result.sample_rate
    duration = min(result.frames / rate, duration_s if duration_s is not None else float("inf"))
    curve = [p for p in result.structure.loudness_curve if p.position < duration * rate]
    if duration < 12 or not curve:
        return None
    floor = max(-55, median(p.db for p in curve) - 12)
    active = [p.position / rate for p in curve if p.db >= floor]
    if len(active) < 6:
        return None
    bars = [v / rate for v in result.rhythm.downbeats if 0 <= v < duration * rate]
    if len(bars) < 4:
        return None
    bar = median(b - a for a, b in pairwise(bars))
    if not 0.8 <= bar <= 6:
        return None
    # Leave one complete instrumental bar on either side of the usable audio.
    starts = [b for b in bars if b >= active[0] + bar - 0.1]
    ends = [b for b in bars if b <= active[-1] - bar + 0.1]
    if not starts or not ends or ends[-1] - starts[0] < max(6, duration * 0.45):
        return None
    return Window(
        start_s=round(starts[0], 2),
        end_s=round(ends[-1], 2),
        duration_s=round(duration, 2),
        evidence="Estimated from level and downbeats",
    )


def guide(text: str, window: Window) -> tuple[str, str]:
    """Leave user-authored section markers intact. A stereo singer may ignore these cues."""
    text = text.strip()
    tags = {line.strip().lower() for line in text.splitlines()}
    if not tags.intersection({"[intro]", "[instrumental intro]"}):
        text = "[Intro]\n" + text
    if not tags.intersection({"[outro]", "[instrumental outro]"}):
        text += "\n[Outro]"
    direction = (
        f"Instrumental intro until {window.start_s:g}s, lead vocal in front, "
        f"instrumental outro from {window.end_s:g}s. Keep accompaniment sparse under lyrics."
    )
    return text, direction
