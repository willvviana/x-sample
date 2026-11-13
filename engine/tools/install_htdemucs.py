r"""Install the HTDemucs research export into the local model store. RESEARCH EVALUATION ONLY.

    uv run python tools/install_htdemucs.py <dir with htdemucs-core.onnx and reference.npz>

The file is verified against the size and SHA-256 pinned in xsample.separation.htdemucs and
copied atomically to %LOCALAPPDATA%\X-Sample\models\htdemucs-research\. The PyTorch reference
(one generated segment and upstream's output for it) is stored next to it for the parity test.
Nothing is downloaded and registry.json is not touched: this is not a product model
(docs/SEPARATION_EVAL_PROTOCOL.md).
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from xsample.separation import htdemucs

REFERENCE = "reference.npz"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    source = Path(sys.argv[1])
    data = (source / htdemucs.FILENAME).read_bytes()
    if (hashlib.sha256(data).hexdigest(), len(data)) != htdemucs.PINNED:
        print("the export does not match the pinned hash and size; nothing installed")
        return 1
    target = htdemucs.model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    with np.load(source / REFERENCE) as ref:
        np.savez_compressed(target.with_name(REFERENCE), mix=ref["mix"], stems=ref["stems"])
    print("installed", target)
    htdemucs.load_verified()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
