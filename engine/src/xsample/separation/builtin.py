"""Built-in separators that need no weights. Test doubles, not product models.

`MidSideSeparator` splits a stereo signal into its centre and its sides. It is exactly
linear and memoryless, so overlap-add through the engine must reproduce what processing the
whole signal at once would give. That makes it a precise check of the engine, stem storage
and provenance without downloading anything. It does not separate instruments: its stems are
named `center` and `sides`, never `vocals` or `drums`, and every record made from it says so.

The `test-*` fault models let integration tests exercise the worker (slow, crash, bad output)
through a real process. All of them are marked `test_double`; the job refuses them unless the
caller passes `allow_test_double`, which only tests do.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import numpy as np

from xsample.separation import htdemucs
from xsample.separation.engine import Audio, Separator, SeparatorInfo
from xsample.separation.registry import SeparatorRegistry
from xsample.separation.rights import no_weights

MID_SIDE_ID = "test-mid-side"
SLOW_ID = "test-slow"
CRASH_ID = "test-crash"
BAD_SHAPE_ID = "test-bad-shape"
NAN_ID = "test-nan"

TEST_DOUBLE_NOTE = (
    "Test double: a mid/side split with no weights. It does not separate vocals or "
    "instruments and must not be offered as separation."
)


def _info(model_id: str, segment_samples: int, overlap: float) -> SeparatorInfo:
    return SeparatorInfo(
        id=model_id,
        version="1",
        stems=("center", "sides"),
        sample_rate=44100,
        channels=2,
        segment_samples=segment_samples,
        default_overlap=overlap,
        identity=f"builtin:{model_id}:1",
        license=no_weights(model_id, "2026-11-05"),
        test_double=True,
    )


class MidSideSeparator:
    def __init__(
        self,
        segment_samples: int = 4096,
        overlap: float = 0.5,
        model_id: str = MID_SIDE_ID,
    ) -> None:
        self.info = _info(model_id, segment_samples, overlap)
        self._calls = 0

    def _split(self, segment: Audio) -> dict[str, Audio]:
        center = np.repeat(segment.mean(axis=0, keepdims=True), 2, axis=0).astype(np.float32)
        return {"center": center, "sides": (segment - center).astype(np.float32)}

    def separate(self, segment: Audio) -> dict[str, Audio]:
        self._calls += 1
        if self.info.id == SLOW_ID:
            time.sleep(0.02)
        elif self.info.id == CRASH_ID and self._calls == 3:
            os._exit(3)  # simulates a native crash inside a model runtime
        elif self.info.id == BAD_SHAPE_ID:
            return {"center": segment[:, :-1].copy(), "sides": segment[:, :-1].copy()}
        elif self.info.id == NAN_ID and self._calls == 2:
            out = self._split(segment)
            out["center"][0, 0] = np.nan
            return out
        return self._split(segment)


def default_registry() -> SeparatorRegistry:
    """Every separator this build knows: test doubles, plus research models when enabled."""
    registry = SeparatorRegistry()
    for model_id in (MID_SIDE_ID, SLOW_ID, CRASH_ID, BAD_SHAPE_ID, NAN_ID):
        proto = MidSideSeparator(model_id=model_id)
        registry.register(proto.info, _factory(model_id))
    if htdemucs.research_models_enabled():
        # Research evaluation only, and only when asked for: never part of the product.
        registry.register(htdemucs.info(), htdemucs.HTDemucsSeparator)
    return registry


def _factory(model_id: str) -> Callable[[str], Separator]:
    def make(backend: str) -> Separator:
        del backend  # CPU only: the test doubles have no accelerated path
        return MidSideSeparator(model_id=model_id)

    return make
