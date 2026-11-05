"""A deterministic float32 WAV writer.

libsndfile stamps float WAV files with the write time (a PEAK chunk), so two identical
separations give files with different bytes and different file hashes. Stems are stored
content-addressed and repaired by re-running the separation, so the same samples must give the
same file. This writer emits a fixed layout (fmt, fact, data) and nothing time dependent.
libsndfile and ffmpeg read the result like any float WAV.

Not supported: RF64. The data chunk is limited to 4 GiB; callers cap the frame count.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import IO

import numpy as np
import numpy.typing as npt

WAVE_FORMAT_IEEE_FLOAT = 3
HEADER_BYTES = 58  # RIFF(12) + fmt(8+18) + fact(8+4) + data header(8)
MAX_DATA_BYTES = 0xFFFFFFFF - 4096


class FloatWavWriter:
    def __init__(self, path: Path, rate: int, channels: int) -> None:
        self._rate, self._channels = rate, channels
        self._frames = 0
        self._closed = False
        self._file: IO[bytes] = path.open("wb")
        self._file.write(self._header(0))

    def _header(self, frames: int) -> bytes:
        block = 4 * self._channels
        data = frames * block
        return (
            b"RIFF"
            + struct.pack("<I", HEADER_BYTES - 8 + data)
            + b"WAVE"
            + b"fmt "
            + struct.pack(
                "<IHHIIHHH",
                18,
                WAVE_FORMAT_IEEE_FLOAT,
                self._channels,
                self._rate,
                self._rate * block,
                block,
                32,
                0,
            )
            + b"fact"
            + struct.pack("<II", 4, frames)
            + b"data"
            + struct.pack("<I", data)
        )

    @property
    def frames(self) -> int:
        return self._frames

    def write(self, block: npt.NDArray[np.float32]) -> None:
        """`block` is (frames, channels) float32."""
        if block.ndim != 2 or block.shape[1] != self._channels:
            raise ValueError("block must be shaped (frames, channels)")
        if (self._frames + len(block)) * 4 * self._channels > MAX_DATA_BYTES:
            raise ValueError("stem too long for a WAV file")
        self._file.write(np.ascontiguousarray(block, dtype="<f4").tobytes())
        self._frames += len(block)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._file.seek(0)
            self._file.write(self._header(self._frames))
            self._file.flush()
            os.fsync(self._file.fileno())
        finally:
            self._file.close()
