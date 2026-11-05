"""Built-in separators that need no weights. Test doubles, not product models.

`MidSideSeparator` splits a stereo signal into its centre and its sides. It is exactly
linear and memoryless, so overlap-add through the engine must reproduce what processing the
whole signal at once would give. That makes it a precise check of the engine, stem storage
and provenance without downloading anything. It does not separate instruments.
"""

from __future__ import annotations

import numpy as np

from xsample.separation.engine import Audio, SeparatorInfo
from xsample.separation.rights import no_weights

MID_SIDE_ID = "test-mid-side"


class MidSideSeparator:
    def __init__(self, segment_samples: int = 4096, overlap: float = 0.5) -> None:
        self.info = SeparatorInfo(
            id=MID_SIDE_ID,
            version="1",
            stems=("center", "sides"),
            sample_rate=44100,
            channels=2,
            segment_samples=segment_samples,
            default_overlap=overlap,
            identity="builtin:mid-side:1",
            license=no_weights(MID_SIDE_ID, "2026-11-05"),
            test_double=True,
        )

    def separate(self, segment: Audio) -> dict[str, Audio]:
        center = np.repeat(segment.mean(axis=0, keepdims=True), 2, axis=0).astype(np.float32)
        return {"center": center, "sides": (segment - center).astype(np.float32)}
