"""The assistant's local language model: pinned files and one constrained completion.

Qwen3-4B-Instruct-2507 (Apache-2.0, Q4_K_M GGUF) runs through llama.cpp's `llama-completion`
(MIT), started as a child of a worker process, never in the API process. Its output is
constrained by a JSON schema (llama.cpp turns it into a grammar), so it can only produce a
reply and a list of the actions the schema names; the engine validates and resolves that list
again before anything runs (`planner.py`). The model has no tools of its own: no shell, no
files, no network.

Nothing here downloads anything; the files are installed by `tools/install_assistant.py` and
verified against `PINNED` (the trust root) before every use.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xsample.generation import runtime

MODEL_NAME = "Qwen3-4B-Instruct-2507"
MODEL_FILE = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MODEL_SOURCE = (
    "https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF "
    "(revision 4edb920b6f14e3b9284d4502a6485103d72cde05), quantized from "
    "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507"
)
MODEL_LICENSE = "Apache-2.0 (weights, as published by Qwen)"
LLAMA_BUILD = "b12435"
LLAMA_ZIP = f"llama-{LLAMA_BUILD}-bin-win-vulkan-x64.zip"
LLAMA_SOURCE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/{LLAMA_ZIP}"
LLAMA_LICENSE = "MIT (llama.cpp)"

# file -> (size in bytes, SHA-256). The model's is the LFS object id of the pinned revision;
# the runtime's is the digest GitHub publishes for the release asset.
PINNED: dict[str, tuple[int, str]] = {
    MODEL_FILE: (2497280448, "8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc"),
    LLAMA_ZIP: (38295673, "b7738d84debfa15fb334932f6172fbb8dd1e4ce155bd363ab71e0c8e9061f6eb"),
}
CONTEXT_TOKENS = 6144
MAX_REPLY_TOKENS = 700
LLAMA_RUNTIME_DIR = f"llama.cpp-{LLAMA_BUILD}"


@dataclass(frozen=True)
class Paths:
    data_dir: Path

    @property
    def model(self) -> Path:
        return self.data_dir / "models" / "qwen3-4b-instruct-2507" / MODEL_FILE

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtimes" / LLAMA_RUNTIME_DIR

    @property
    def completion(self) -> Path:
        return self.runtime_dir / "llama-completion.exe"

    @property
    def runtime_zip(self) -> Path:
        return self.data_dir / "model-sources" / "llama.cpp" / LLAMA_ZIP


def problem(paths: Paths) -> str | None:
    """Why the language model cannot run, cheaply (sizes only; workers hash the files)."""
    if not paths.completion.is_file():
        return "The llama.cpp runtime is not installed (tools/install_assistant.py)"
    try:
        size = paths.model.stat().st_size
    except OSError:
        return f"The language model {MODEL_FILE} is not installed (tools/install_assistant.py)"
    if size != PINNED[MODEL_FILE][0]:
        return f"{MODEL_FILE} has the wrong size"
    return None


def describe() -> dict[str, str]:
    return {
        "name": MODEL_NAME,
        "file": MODEL_FILE,
        "source": MODEL_SOURCE,
        "license": MODEL_LICENSE,
        "runtime": f"llama.cpp {LLAMA_BUILD} ({LLAMA_LICENSE})",
    }


class ModelFailed(Exception):
    """The completion could not be produced or did not parse."""


def extract_json(text: str) -> dict[str, Any]:
    """The JSON object the model wrote (the grammar makes it the whole output)."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ModelFailed("The language model returned no JSON")
    try:
        data = json.loads(text[start : end + 1])
    except ValueError as exc:
        raise ModelFailed(f"The language model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelFailed("The language model returned something other than an object")
    return data


def _complete(
    paths: Paths,
    work: Path,
    prompt: str,
    schema: dict[str, Any],
    device: str,
    cancelled: Callable[[], bool],
    timeout_s: float,
) -> str:
    prompt_file, schema_file, log_file = work / "prompt.txt", work / "schema.json", work / "llm.log"
    prompt_file.write_text(prompt, "utf-8")
    schema_file.write_text(json.dumps(schema), "utf-8")
    args = [
        str(paths.completion), "-m", str(paths.model), "-f", str(prompt_file),
        "-jf", str(schema_file), "-no-cnv", "--no-display-prompt", "--no-warmup",
        "-n", str(MAX_REPLY_TOKENS), "-c", str(CONTEXT_TOKENS), "--temp", "0", "-s", "1",
        "-t", "8",
    ]  # fmt: skip
    args += ["--device", "none", "-ngl", "0"] if device == "cpu" else [
        "--device", "Vulkan0", "-ngl", "99"]  # fmt: skip
    with log_file.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            args,
            cwd=str(work),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + timeout_s
        try:
            while proc.poll() is None:
                if cancelled():
                    raise ModelFailed("cancelled")
                if time.monotonic() > deadline:
                    raise ModelFailed(f"The language model took longer than {timeout_s:.0f} s")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)
        assert proc.stdout is not None
        out = proc.stdout.read().decode("utf-8", errors="replace")
    if proc.returncode != 0:
        tail = log_file.read_text("utf-8", errors="replace").strip().splitlines()[-3:]
        raise ModelFailed(f"llama.cpp exited with {proc.returncode}: {' | '.join(tail)}")
    return out


def plan_with_model(
    params: dict[str, Any],
    progress: Callable[[float, str], None],
    cancelled: Callable[[], bool],
) -> dict[str, Any]:
    """The worker side of an `assistant_plan` job: verify, complete, parse."""
    paths = Paths(Path(params["data_dir"]))
    progress(0.02, "Checking the language model")

    def tick() -> None:
        if cancelled():
            raise ModelFailed("cancelled")

    for name, path in ((MODEL_FILE, paths.model),):
        runtime.verify_file(path, PINNED[name], tick)
    if not paths.completion.is_file():
        raise runtime.RuntimeMissing("The llama.cpp runtime is not installed")
    work = Path(params["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    devices = ["vulkan", "cpu"] if params.get("backend") == "vulkan" else ["cpu"]
    started = time.monotonic()
    # The job model stores the schema under `schema_` (`schema` shadows a pydantic name).
    schema = params.get("schema_") or params["schema"]
    try:
        for device in devices:
            progress(0.1, f"Thinking ({'GPU' if device == 'vulkan' else 'CPU'})")
            attempt = time.monotonic()
            try:
                text = _complete(paths, work, params["prompt"], schema, device,
                                 cancelled, float(params.get("timeout_s", 240)))  # fmt: skip
                data = extract_json(text)
            except ModelFailed as exc:
                if str(exc) == "cancelled" or device == devices[-1]:
                    raise
                notes.append(f"{device} failed ({exc}); answered on the CPU instead")
                continue
            return {
                "data": data,
                "raw": text[-4000:],
                "device": device,
                "seconds": round(time.monotonic() - attempt, 2),
                "total_seconds": round(time.monotonic() - started, 2),
                "notes": notes,
                "model": describe(),
            }
        raise ModelFailed("no device could run the language model")
    finally:
        with contextlib.suppress(OSError):
            for child in work.iterdir():
                child.unlink()
            work.rmdir()
