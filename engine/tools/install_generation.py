"""Check or install the generation runtimes and models (docs/GENERATION.md, ADR-0025).

Without arguments this only reports what is installed and whether each file matches its pin.
With `--install` it fetches what is missing, after showing the sizes and asking:

- acestep.cpp at the pinned commit, built from source with Vulkan (needs Git, CMake, Ninja,
  the MSVC build tools and the Vulkan SDK; nothing prebuilt is downloaded),
- the five ACE-Step 1.5 GGUF files (about 8.2 GB), each verified against `runtime.PINNED`,
- FluidSynth (official release zip, verified) and the GeneralUser GS SoundFont (verified).

Everything goes under the data folder (`%LOCALAPPDATA%\\X-Sample`), never into the repository.
The engine itself never downloads anything.

    uv run python tools/install_generation.py            # report only
    uv run python tools/install_generation.py --install  # fetch what is missing
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from xsample.generation import runtime

SOUNDFONT_URL = (
    "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/"
    "684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2"
)
FLUIDSYNTH_URL = (
    "https://github.com/FluidSynth/fluidsynth/releases/download/"
    f"v{runtime.FLUIDSYNTH_VERSION}/fluidsynth-v{runtime.FLUIDSYNTH_VERSION}-win10-x64-cpp11.zip"
)
TOOLS = ("ace-synth.exe", "ace-lm.exe")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def matches(path: Path, pinned: tuple[int, str]) -> bool:
    return path.is_file() and path.stat().st_size == pinned[0] and sha256(path) == pinned[1]


def download(url: str, dest: Path, pinned: tuple[int, str] | None, sha: str | None = None) -> None:
    """Download to a temporary name and keep the file only if it matches its checksum."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "x-sample-installer"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:  # noqa: S310
        done = 0
        while block := response.read(1 << 22):
            out.write(block)
            done += len(block)
            print(f"\r  {dest.name}: {done / 2**20:,.0f} MiB", end="", flush=True)
    print()
    actual = sha256(part)
    expected = pinned[1] if pinned else sha
    if actual != expected or (pinned and part.stat().st_size != pinned[0]):
        part.unlink()
        raise SystemExit(f"{dest.name}: checksum mismatch (got {actual}); nothing was installed")
    part.replace(dest)


def vcvars() -> Path | None:
    program_files = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    found = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    script = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    return script if found and script.is_file() else None


def build_acestep(paths: runtime.Paths) -> None:
    source = paths.acestep_bin.parent.parent
    missing = [tool for tool in ("git", "cmake", "ninja") if shutil.which(tool) is None]
    env_script = vcvars()
    if missing or env_script is None or not os.environ.get("VULKAN_SDK"):
        raise SystemExit(
            "Building acestep.cpp needs Git, CMake, Ninja, the MSVC build tools and the Vulkan "
            f"SDK. Missing: {', '.join(missing) or 'MSVC build tools or VULKAN_SDK'}"
        )
    git = shutil.which("git") or "git"
    if not (source / ".git").is_dir():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([git, "clone", runtime.ACESTEP_REPO, str(source)], check=True)
    subprocess.run([git, "-C", str(source), "fetch", "origin"], check=True)
    subprocess.run(
        [git, "-C", str(source), "checkout", "--detach", runtime.ACESTEP_COMMIT], check=True
    )
    subprocess.run(
        [git, "-C", str(source), "submodule", "update", "--init", "--recursive"], check=True
    )
    command = (
        f'call "{env_script}" && cmake -S . -B build -G "Ninja Multi-Config" -DGGML_VULKAN=ON '
        "&& cmake --build build --config Release"
    )
    subprocess.run(["cmd", "/d", "/s", "/c", command], cwd=source, check=True)  # noqa: S607


def report(paths: runtime.Paths) -> list[str]:
    """Print the state of every piece; returns the names of what is missing or wrong."""
    missing = []
    head = "(not cloned)"
    source = paths.acestep_bin.parent.parent
    if (source / ".git").is_dir() and shutil.which("git"):
        head = subprocess.run(
            [shutil.which("git") or "git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    built = all((paths.acestep_bin / tool).is_file() for tool in TOOLS)
    ok = built and head == runtime.ACESTEP_COMMIT
    print(
        f"[{'ok' if ok else 'MISSING'}] acestep.cpp {head[:12]} (pinned "
        f"{runtime.ACESTEP_COMMIT[:12]}), tools built: {built}"
    )
    if not ok:
        missing.append("acestep.cpp")
    for name, pinned in runtime.PINNED.items():
        ok = matches(paths.acestep_models / name, pinned)
        print(f"[{'ok' if ok else 'MISSING'}] {name}  {pinned[0] / 2**30:.2f} GiB  {pinned[1]}")
        if not ok:
            missing.append(name)
    ok = paths.fluidsynth.is_file()
    print(
        f"[{'ok' if ok else 'MISSING'}] FluidSynth {runtime.FLUIDSYNTH_VERSION}  "
        f"zip {runtime.FLUIDSYNTH_ZIP_SHA256}"
    )
    if not ok:
        missing.append("fluidsynth")
    ok = matches(paths.soundfont, runtime.SOUNDFONT_PINNED)
    print(
        f"[{'ok' if ok else 'MISSING'}] {runtime.SOUNDFONT}  "
        f"{runtime.SOUNDFONT_PINNED[0] / 2**20:.1f} MiB  {runtime.SOUNDFONT_PINNED[1]}"
    )
    if not ok:
        missing.append(runtime.SOUNDFONT)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--install", action="store_true", help="fetch and build what is missing")
    parser.add_argument("--yes", action="store_true", help="do not ask before downloading")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample",
    )
    args = parser.parse_args()
    paths = runtime.Paths(args.data_dir)
    print(f"Data folder: {args.data_dir}")
    missing = report(paths)
    if not missing:
        print("Everything is installed and matches its pin.")
        return 0
    if not args.install:
        print("Run again with --install to fetch what is missing.")
        return 1
    size = sum(runtime.PINNED[name][0] for name in missing if name in runtime.PINNED)
    print(f"Will fetch: {', '.join(missing)} (model files: {size / 2**30:.1f} GiB)")
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        return 1
    if "acestep.cpp" in missing:
        build_acestep(paths)
    for name in missing:
        if name in runtime.PINNED:
            download(
                f"{runtime.ACESTEP_WEIGHTS}/resolve/main/{name}",
                paths.acestep_models / name,
                runtime.PINNED[name],
            )
    if "fluidsynth" in missing:
        root = args.data_dir / "runtimes" / f"fluidsynth-{runtime.FLUIDSYNTH_VERSION}"
        archive = root / "fluidsynth.zip"
        download(FLUIDSYNTH_URL, archive, None, runtime.FLUIDSYNTH_ZIP_SHA256)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
        archive.unlink()
    if runtime.SOUNDFONT in missing:
        download(SOUNDFONT_URL, paths.soundfont, runtime.SOUNDFONT_PINNED)
    return 0 if not report(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
