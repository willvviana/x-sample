"""Golden values of the CREMA front end (pumpp 0.6.0 HCQTMag over librosa 0.10.2.post1) for
the deterministic signal of tests/test_chord_model.py, and of the exported model for them.

Not part of the engine environment. Run in the isolated export venv of tools/export_crema.py
with `librosa==0.10.2.post1 pumpp==0.6.0` added (numba replaced by a no-op module when its
DLLs are blocked) and the pinned `pump.pkl` from crema d46b867:

    <tmp>/.venv/Scripts/python.exe -I tools/hcqt_reference.py pump.pkl
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

SR = 44100
PUMP_SHA256 = "73034e05996ed1f5979a2bfbd63c5061f074f57a0670e26b8a71808181845ec6"


def signal() -> np.ndarray:
    """C major (C4 E4 G4) for 1.5 s, then A minor (A3 C4 E4) for 1.5 s; 4 partials each."""
    t = np.arange(int(1.5 * SR)) / SR
    out = []
    for chord in ((261.63, 329.63, 392.0), (220.0, 261.63, 329.63)):
        y = sum(0.1 / k * np.sin(2 * np.pi * k * f * t) for f in chord for k in range(1, 5))
        out.append(y)
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    data = Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(data).hexdigest() != PUMP_SHA256:
        raise SystemExit("pump.pkl does not match the pinned SHA-256 (crema d46b867)")
    pump = pickle.loads(data)  # noqa: S301 - pinned file from the reviewed commit
    x = pump["cqt"].transform(signal(), SR)["cqt/mag"][0]
    print("shape", x.shape)
    for frame in (8, 24):
        for h in (0, 1):
            top = np.argsort(-x[frame, :, h])[:4]
            print(frame, h, [(int(b), round(float(x[frame, b, h]), 3)) for b in top])
    print("mean", round(float(x.mean()), 4), "min", round(float(x.min()), 3))
    np.save("hcqt_reference_x.npy", x)


if __name__ == "__main__":
    main()
