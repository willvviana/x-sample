"""Opt-in offline transcription of a working copy. No device or network access."""

import hashlib
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

CLI_HASH = "331dba46d6427105d2b802cdbc7eae916ea1c5abf9b0d3b5cfe460d8db8e4366"
MODEL_HASH = "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2"


def transcribe(
    data: Path,
    media: Path,
    seconds: float,
    language: str,
    progress: Callable[[float, str], None],
    check: Callable[[], None],
) -> str:
    cli = data / "runtimes/whisper.cpp-b5454/Release/whisper-cli.exe"
    model = data / "models/whisper/ggml-large-v3-turbo-q5_0.bin"
    for path, digest in ((cli, CLI_HASH), (model, MODEL_HASH)):
        if not path.is_file():
            raise ValueError("The optional Whisper runtime or model is missing")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Whisper file failed verification")
        check()

    def run(args: list[str]) -> None:
        with subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as child:
            try:
                while child.poll() is None:
                    check()
                    try:
                        child.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
                if child.returncode:
                    raise ValueError("Could not decode or transcribe this recording")
            finally:
                if child.poll() is None:
                    child.kill()

    parts = []
    with TemporaryDirectory() as folder:
        wav = Path(folder) / "speech.wav"
        for start in range(0, int(seconds + 0.999999), 60):
            check()
            progress(start / seconds, "Transcribing locally")
            out = Path(folder) / str(start)
            run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(start),
                    "-i",
                    str(media),
                    "-t",
                    "60",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav),
                ]
            )
            # Whisper sometimes invents text for silent input, including trailing padding.
            audio, _ = sf.read(wav, dtype="float32")
            if not len(audio) or np.max(np.abs(audio)) < 0.0001:
                continue
            run(
                [
                    str(cli),
                    "-m",
                    str(model),
                    "-f",
                    str(wav),
                    "-l",
                    language,
                    "-ng",
                    "-t",
                    "4",
                    "-otxt",
                    "-of",
                    str(out),
                    "-np",
                ]
            )
            parts.append(out.with_suffix(".txt").read_text(encoding="utf-8").strip())
    return "\n".join(parts).strip()
