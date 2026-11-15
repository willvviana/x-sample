"""ACE-Step 1.5 through the acestep.cpp command-line tools (ADR-0025).

Two tools are used: `ace-lm` (the language model: lyrics, metadata and audio codes) and
`ace-synth` (text encoder, diffusion transformer and VAE: the audio). They run as children of
the worker process, never in the API process.

Verified on the reference GPU (RX 5700 XT, Vulkan), 2026-11-15:
- `ace-synth` on Vulkan matches its CPU output for the same seed (spectrogram correlation
  0.98), so Vulkan is used for synthesis.
- `ace-lm` on Vulkan writes garbage with flash attention on, and sane text with `--no-fa`.
  It therefore always runs with `--no-fa` on Vulkan, its text is checked, and it is run
  again on CPU when the check fails.
A Vulkan failure of either tool is retried on CPU and the result says so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from xsample.generation import runtime
from xsample.generation.proc import ChildFailed, run_child

Progress = Callable[[float, str], None]
CPU_ATTEMPTS = 3

_DIT_STEP = re.compile(r"\[DiT\] Step (\d+)/(\d+)")
_LM_STEP = re.compile(r"\[LM-Phase(\d)\] Step (\d+)")
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


def looks_like_text(text: str) -> bool:
    """False for the degenerate output a broken LM run produces (digits, one token repeated)."""
    words = _WORD.findall(text)
    if len(words) < 6:
        return False
    letters = sum(ch.isalpha() for ch in text)
    visible = sum(not ch.isspace() for ch in text)
    if visible == 0 or letters / visible < 0.6:
        return False
    return len({w.lower() for w in words}) >= max(4, len(words) // 8)


def _device_args(device: str) -> list[str]:
    return ["--device", "CPU"] if device == "cpu" else ["--device", "Vulkan0"]


def verify_models(paths: runtime.Paths, names: list[str], tick: Callable[[], None]) -> None:
    for name in names:
        runtime.verify_file(paths.acestep_models / name, runtime.PINNED[name], tick)


def run_lm(
    paths: runtime.Paths,
    workdir: Path,
    request: dict[str, Any],
    device: str,
    progress: Progress,
    cancelled: Callable[[], bool],
    check_fields: tuple[str, ...] = (),
) -> tuple[dict[str, Any], str, list[str]]:
    """Run ace-lm on `request`; returns (its output request, device used, notes)."""
    notes: list[str] = []
    req = {**request, "lm_model": runtime.LM}
    path = workdir / "lm.json"
    out = workdir / "lm0.json"

    def attempt(dev: str) -> dict[str, Any] | None:
        path.write_text(json.dumps(req), "utf-8")
        out.unlink(missing_ok=True)

        def on_line(line: str) -> None:
            m = _LM_STEP.search(line)
            if m:
                what = "Writing" if m.group(1) == "1" else "Planning the audio"
                progress(0.5, f"{what} (language model on {dev}, step {m.group(2)})")

        args = ["--no-fa"] if dev == "vulkan" else []
        run_child(
            [
                paths.acestep_bin / "ace-lm.exe",
                "--models",
                paths.acestep_models,
                "--request",
                path,
                *_device_args(dev),
                *args,
            ],
            cwd=workdir,
            cancelled=cancelled,
            on_line=on_line,
        )
        try:
            data = json.loads(out.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        for name in check_fields:
            if not looks_like_text(str(data.get(name, ""))):
                return None
        return data

    progress(0.05, f"Loading the language model ({device})")
    result: dict[str, Any] | None = None
    if device == "vulkan":
        try:
            result = attempt("vulkan")
            if result is None:
                notes.append("The language model's GPU output failed its check; it ran on CPU.")
        except ChildFailed as exc:
            notes.append(f"The language model failed on the GPU ({exc}); it ran on CPU.")
        if result is not None:
            return result, "vulkan", notes
    # About one CPU run in three also fails the text check (measured 2026-11-15, 2 of 6), so the
    # model is asked again, with another seed when the request fixed one.
    for retry in range(CPU_ATTEMPTS):
        if retry:
            if req.get("seed") is not None:
                req["seed"] = int(req["seed"]) + 7919 * retry
            notes.append("The language model's text failed its check; it was asked again.")
        result = attempt("cpu")
        if result is not None:
            return result, "cpu", notes
    raise ChildFailed("ace-lm.exe", 0, ["the language model did not produce usable text"])


def run_synth(
    paths: runtime.Paths,
    workdir: Path,
    request: dict[str, Any],
    device: str,
    progress: Progress,
    cancelled: Callable[[], bool],
    src_audio: Path | None = None,
    ref_audio: Path | None = None,
) -> tuple[Path, str, list[str]]:
    """Run ace-synth; returns (the 48 kHz stereo WAV it wrote, device used, notes)."""
    notes: list[str] = []
    req = {**request, "output_format": "wav16", "synth_batch_size": 1}
    path = workdir / "synth.json"
    out = workdir / "synth0.wav"

    def attempt(dev: str) -> None:
        path.write_text(json.dumps(req), "utf-8")
        out.unlink(missing_ok=True)

        def on_line(line: str) -> None:
            m = _DIT_STEP.search(line)
            if m:
                i, n = int(m.group(1)), int(m.group(2))
                progress(0.2 + 0.55 * i / n, f"Generating audio on {dev} (step {i}/{n})")
            elif "[VAE-Enc]" in line:
                progress(0.08, f"Reading the source audio ({dev})")
            elif "Load VAE-Dec" in line:
                progress(0.78, f"Decoding audio ({dev})")

        argv: list[str | Path] = [
            paths.acestep_bin / "ace-synth.exe",
            "--models",
            paths.acestep_models,
            "--request",
            path,
            *_device_args(dev),
        ]
        if src_audio is not None:
            argv += ["--src-audio", src_audio]
        if ref_audio is not None:
            argv += ["--ref-audio", ref_audio]
        run_child(argv, cwd=workdir, cancelled=cancelled, on_line=on_line)
        if not out.is_file() or out.stat().st_size < 1024:
            raise ChildFailed("ace-synth.exe", 0, ["no audio was written"])

    progress(0.02, f"Loading the audio model ({device})")
    if device == "vulkan":
        try:
            attempt("vulkan")
            return out, "vulkan", notes
        except ChildFailed as exc:
            notes.append(f"Generation failed on the GPU ({exc}); it ran on CPU, which is slower.")
    attempt("cpu")
    return out, "cpu", notes
