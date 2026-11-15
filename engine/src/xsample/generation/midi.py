"""A minimal Standard MIDI File writer (format 0) for the arranger.

Notes are placed in seconds, not in musical time: the file uses a fixed 120 bpm at 480 ticks
per quarter note, so one second is exactly 960 ticks. That keeps a part locked to the beat
positions that were measured in the recording, even when its tempo drifts.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

TICKS_PER_SECOND = 960
DRUM_CHANNEL = 9


@dataclass(frozen=True)
class Note:
    start: float  # seconds
    duration: float  # seconds
    pitch: int  # MIDI note number
    velocity: int  # 1..127
    channel: int = 0


def _varlen(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def write_midi(path: Path, notes: list[Note], programs: dict[int, int]) -> None:
    """Write `notes` with one program per channel (the drum channel needs none)."""
    events: list[tuple[int, int, bytes]] = []  # (tick, order, data); note-offs sort first
    for n in notes:
        if not (0 <= n.pitch <= 127) or n.duration <= 0:
            continue
        on = max(0, round(n.start * TICKS_PER_SECOND))
        off = max(on + 1, round((n.start + n.duration) * TICKS_PER_SECOND))
        vel = max(1, min(127, n.velocity))
        events.append((on, 1, bytes([0x90 | n.channel, n.pitch, vel])))
        events.append((off, 0, bytes([0x80 | n.channel, n.pitch, 0])))
    events.sort(key=lambda e: (e[0], e[1]))

    track = bytearray()
    track += b"\x00\xff\x51\x03" + (500_000).to_bytes(3, "big")  # 120 bpm
    for channel, program in sorted(programs.items()):
        if channel != DRUM_CHANNEL:
            track += b"\x00" + bytes([0xC0 | channel, program & 0x7F])
    last = 0
    for tick, _order, data in events:
        track += _varlen(tick - last) + data
        last = tick
    track += b"\x00\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
    path.write_bytes(header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track))
