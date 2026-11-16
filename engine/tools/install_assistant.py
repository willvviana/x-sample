"""Check or install the assistant's language model and llama.cpp runtime (ADR-0028).

Without arguments this only reports what is installed and whether each file matches its pin.
With `--install` it fetches what is missing, after showing the sizes and asking:

- llama.cpp `b12435` Windows Vulkan build (official release zip, MIT, about 38 MB), verified
  against `llm.PINNED` and unpacked into `runtimes/llama.cpp-b12435`,
- Qwen3-4B-Instruct-2507 Q4_K_M GGUF (Apache-2.0, about 2.5 GB), verified the same way.

Everything goes under the data folder (`%LOCALAPPDATA%\\X-Sample`), never into the repository.
The engine itself never downloads anything.

    uv run python tools/install_assistant.py            # report only
    uv run python tools/install_assistant.py --install  # fetch what is missing
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

from xsample.assistant import llm

MODEL_URL = (
    "https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/resolve/"
    f"4edb920b6f14e3b9284d4502a6485103d72cde05/{llm.MODEL_FILE}"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _matches(path: Path, name: str) -> bool:
    size, sha = llm.PINNED[name]
    return path.is_file() and path.stat().st_size == size and _sha256(path) == sha


def _fetch(url: str, dest: Path, name: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, part)  # noqa: S310 - pinned https URL, verified below
    size, sha = llm.PINNED[name]
    if part.stat().st_size != size or _sha256(part) != sha:
        part.unlink()
        raise SystemExit(f"{name} does not match its pin; deleted")
    part.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    data = Path(os.environ.get("XSAMPLE_DATA_DIR") or Path(os.environ["LOCALAPPDATA"]) / "X-Sample")
    paths = llm.Paths(data)
    model_ok = _matches(paths.model, llm.MODEL_FILE)
    runtime_ok = paths.completion.is_file()
    print(f"model   {paths.model}: {'ok' if model_ok else 'missing or not matching'}")
    print(f"runtime {paths.completion}: {'ok' if runtime_ok else 'missing'}")
    if model_ok and runtime_ok:
        return 0
    if not args.install:
        return 1
    need = []
    if not runtime_ok and not _matches(paths.runtime_zip, llm.LLAMA_ZIP):
        need.append((llm.LLAMA_SOURCE, paths.runtime_zip, llm.LLAMA_ZIP))
    if not model_ok:
        need.append((MODEL_URL, paths.model, llm.MODEL_FILE))
    total = sum(llm.PINNED[n][0] for _u, _d, n in need) / 1e9
    if need and input(f"Download {total:.2f} GB? [y/N] ").strip().lower() != "y":
        return 1
    for url, dest, name in need:
        _fetch(url, dest, name)
    if not runtime_ok:
        paths.runtime_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(paths.runtime_zip) as archive:
            for member in archive.namelist():
                target = (paths.runtime_dir / member).resolve()
                if paths.runtime_dir.resolve() not in target.parents:
                    raise SystemExit(f"unsafe path in the archive: {member}")
            archive.extractall(paths.runtime_dir)
    print("installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
