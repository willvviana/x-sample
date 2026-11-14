"""HTDemucs (`htdemucs`, checkpoint 955717e8) as a separator. RESEARCH EVALUATION ONLY.

The weights have no license grant: the code is MIT, the maintainer says the weights' license
"is not clear", and the training data was research-only (MUSDB18-HQ) or undisclosed. The owner
approved research-only local evaluation on 2026-11-13 (docs/SEPARATION_EVAL_PROTOCOL.md). That
is the only purpose the evidence below allows: local editing and publishing stay refused by
`SeparatorRegistry.open`, and stems made here carry this evidence in their provenance.

The model is not part of the product. It is registered only when `XSAMPLE_RESEARCH_MODELS=1`
is set in the environment (builtin.default_registry), so the application as shipped does not
list it.

The ONNX file holds the network between the spectrogram and the masks (tools/export_htdemucs.py).
The STFT before it and the inverse STFT after it are NumPy here, written to reproduce
`HTDemucs._spec`/`_ispec` (torch.stft: Hann, centred, reflect padding, normalised).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xsample.config import default_data_dir
from xsample.separation.engine import Audio, SeparatorInfo
from xsample.separation.rights import LicenseEvidence, Rights

MODEL_ID = "htdemucs-research"
RESEARCH_ENV = "XSAMPLE_RESEARCH_MODELS"
FILENAME = "htdemucs-core.onnx"
# The trust root for the file: (sha256, size) of the export made from the checkpoint whose own
# SHA-256 is CHECKPOINT_SHA256. registry.json is never consulted.
PINNED: tuple[str, int] = (
    "43a5aa001f9f59fbe0a40a2412ad34464204cf65842c61725ed7c4be48e4c630",
    174264725,
)
CHECKPOINT_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
SOURCES = ("drums", "bass", "other", "vocals")
SAMPLE_RATE = 44100
SEGMENT = 343980  # 7.8 s: the only length the transformer accepts
NFFT = 4096
HOP = 1024
OVERLAP = 0.25  # upstream default
MiB = 1024**2

LICENSE = LicenseEvidence(
    model=MODEL_ID,
    code_license="MIT (facebookresearch/demucs; covers the software only)",
    weights_license=Rights.UNRESOLVED,
    commercial_use=Rights.UNRESOLVED,
    redistribution=Rights.UNRESOLVED,
    training_data=Rights.UNRESOLVED,
    outputs=Rights.UNRESOLVED,
    checked_on="2026-11-13",
    sources=(
        "https://github.com/facebookresearch/demucs/blob/main/LICENSE",
        "https://github.com/adefossez/demucs#readme",
        "https://huggingface.co/adefossez/HTDemucs",
        "https://sigsep.github.io/datasets/musdb.html",
    ),
    notes=(
        "Maintainer: 'The license of the weights is not clear'. Trained on MUSDB18-HQ "
        "(academic purposes only) plus 800 undisclosed songs. Owner decision 2026-11-13: "
        "research-only local evaluation; no publishing or distribution of derived outputs."
    ),
    owner_waivers=("research_eval",),
)


def research_models_enabled() -> bool:
    return os.environ.get(RESEARCH_ENV) == "1"


def model_path(models_dir: Path | None = None) -> Path:
    return (models_dir or default_data_dir() / "models") / MODEL_ID / FILENAME


def identity() -> str:
    return f"{MODEL_ID}:{PINNED[0][:16]}"


def info(backend: str = "cpu") -> SeparatorInfo:
    return SeparatorInfo(
        id=MODEL_ID,
        version="955717e8",
        stems=SOURCES,
        sample_rate=SAMPLE_RATE,
        channels=2,
        segment_samples=SEGMENT,
        default_overlap=OVERLAP,
        identity=identity(),
        license=LICENSE,
        backend=backend,
        backends=("cpu", "directml"),
        # Measured on the reference machine (docs/EVALUATION.md, HTDemucs research evaluation).
        ram_bytes=RAM_BYTES,
        vram_bytes=VRAM_BYTES,
        cancel_latency_s=CANCEL_LATENCY_S,
    )


# Measured in the worker (committed memory, which the Job Object limits): 2.7 GiB on CPU,
# 3.5 GiB on DirectML (its one-off CPU verification is the peak); dedicated VRAM 2.5 GiB.
RAM_BYTES = 3584 * MiB
VRAM_BYTES = 3072 * MiB
# Cancellation is checked between segments. Measured on the reference machine: a CPU
# segment takes 2.7 to 3.5 s; the first DirectML segment (session, strict profiled
# run, CPU parity run) takes 6.7 s. Both exceed the default 3 s grace period, which
# would kill a worker that was about to stop by itself.
CANCEL_LATENCY_S = 12.0


def load_verified(models_dir: Path | None = None) -> bytes:
    """The model bytes, after checking size and SHA-256 of exactly what is returned."""
    path = model_path(models_dir)
    if not path.is_file():
        raise FileNotFoundError(f"{MODEL_ID} is not installed ({FILENAME} is missing)")
    data = path.read_bytes()
    if len(data) != PINNED[1] or hashlib.sha256(data).hexdigest() != PINNED[0]:
        raise ValueError(f"{FILENAME} does not match the pinned export; refusing to load it")
    return data


# --- STFT / inverse STFT (HTDemucs._spec and _ispec) ------------------------------------------

_WINDOW = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(NFFT) / NFFT)  # periodic Hann
_PAD = HOP // 2 * 3


def spectrogram(x: NDArray[np.floating[Any]]) -> NDArray[np.complex128]:
    """(channels, samples) -> complex (channels, NFFT/2, ceil(samples/HOP))."""
    length = x.shape[-1]
    frames = -(-length // HOP)
    padded = np.pad(
        x.astype(np.float64), ((0, 0), (_PAD, _PAD + frames * HOP - length)), mode="reflect"
    )
    padded = np.pad(padded, ((0, 0), (NFFT // 2, NFFT // 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, NFFT, axis=1)[:, ::HOP]
    z = np.fft.rfft(windows * _WINDOW, axis=-1) / np.sqrt(NFFT)
    return np.ascontiguousarray(z.transpose(0, 2, 1)[:, :-1, 2 : 2 + frames])


def inverse_spectrogram(
    z: NDArray[np.complexfloating[Any, Any]], length: int
) -> NDArray[np.float64]:
    """Complex (..., NFFT/2, frames) -> (..., length); the inverse of `spectrogram`."""
    lead = z.shape[:-2]
    z = np.pad(z, [(0, 0)] * len(lead) + [(0, 1), (2, 2)])
    count = z.shape[-1]
    frames = np.fft.irfft(np.moveaxis(z, -1, -2), n=NFFT, axis=-1) * np.sqrt(NFFT) * _WINDOW
    total = NFFT + HOP * (count - 1)
    out = np.zeros((*lead, total), dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    squared = _WINDOW**2
    for i in range(count):
        out[..., i * HOP : i * HOP + NFFT] += frames[..., i, :]
        norm[i * HOP : i * HOP + NFFT] += squared
    start = NFFT // 2 + _PAD
    return out[..., start : start + length] / norm[start : start + length]


def magnitude(z: NDArray[np.complex128]) -> NDArray[np.float32]:
    """Complex-as-channels: (channels, F, T) -> (2*channels, F, T) as re, im per channel."""
    stacked = np.stack([z.real, z.imag], axis=1)  # (C, 2, F, T)
    return stacked.reshape(-1, *z.shape[1:]).astype(np.float32)


def combine(
    spec: NDArray[np.float32], wave: NDArray[np.float32], length: int
) -> NDArray[np.float32]:
    """Network outputs -> stems (sources, channels, length): inverse STFT plus waveform branch."""
    s, c2, f, t = spec.shape
    pairs = spec.astype(np.float64).reshape(s, c2 // 2, 2, f, t)
    z = pairs[:, :, 0] + 1j * pairs[:, :, 1]
    return (inverse_spectrogram(z, length) + wave).astype(np.float32)


# The fused DirectML graph returns wrong numbers for this model on the RX 5700 XT (measured:
# about -85 dB against CPU, values in the thousands). With fusion off every node runs as its
# own DirectML operator and the output matches CPU at 85 dB or better.
DIRECTML_CONFIG = {"ep.dml.disable_graph_fusion": "1"}
PARITY_DB = 40.0
_SILENT_RMS = 1e-4


class HTDemucsSeparator:
    """One 7.8 s stereo segment in, four stems out. Chunking is the engine's (separate_stream).

    DirectML is used only after the first audible segment has run strict and profiled on it
    and matched the CPU result; otherwise the run continues on CPU and `backend_report` says
    why. The two sessions are never alive together, so the worker's peak memory is the larger
    of the two and not their sum.
    """

    def __init__(self, backend: str = "cpu", models_dir: Path | None = None) -> None:
        # Kept only until the backend is settled: verification reopens sessions from it.
        self._model: bytes | None = load_verified(models_dir)
        self.info = info(backend)
        self.backend_report: dict[str, Any] = {"requested": backend, "used": backend}
        self._verified = backend == "cpu"
        self.session: Any = None
        if backend == "cpu":
            self._open("cpu")
        else:
            try:
                self._open("directml", profile=True)
            except Exception as exc:  # the backend could not take the model at all
                self._fall_back(f"DirectML session failed: {str(exc)[:300]}")

    def _open(self, backend: str, profile: bool = False) -> None:
        # Imported here: only worker processes may load onnxruntime (never the API process).
        from xsample.runtime.adapters import get_adapter

        assert self._model is not None
        self.session = get_adapter(backend).create_session(
            self._model,
            strict=True,
            profile=profile,
            mem_pattern=False,
            mem_arena=False,
            session_config=DIRECTML_CONFIG if backend == "directml" else None,
        )

    def _close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None

    def _fall_back(self, reason: str) -> None:
        self._close()
        self._open("cpu")
        self.info = info("cpu")
        self._verified = True
        self.backend_report.update(used="cpu", reason=reason)

    def _run(self, mix: NDArray[np.float32]) -> NDArray[np.float32]:
        mag = magnitude(spectrogram(mix))
        spec, wave = self.session.run({"mix": mix[None], "mag": mag[None]})
        return combine(spec[0], wave[0], SEGMENT)

    def _verify(self, mix: NDArray[np.float32]) -> NDArray[np.float32]:
        """Run `mix` on DirectML and on CPU; keep DirectML only if placement and numbers hold."""
        try:
            gpu = self._run(mix)
            profile = self.session.end_profiling()
        except Exception as exc:
            self._fall_back(f"DirectML run failed: {str(exc)[:300]}")
            return self._run(mix)
        stray = profile.fallback_nodes("DmlExecutionProvider") if profile else ["no profile"]
        self._close()
        self._open("cpu")
        cpu = self._run(mix)
        parity = min(_snr(cpu[i], gpu[i]) for i in range(len(SOURCES)))
        self.backend_report.update(
            parity_db=round(parity, 1) if np.isfinite(parity) else None,
            nodes_outside_directml=stray,
            kernel_events=profile.kernel_events if profile else 0,
        )
        if stray or not np.isfinite(gpu).all() or parity < PARITY_DB:
            self._verified = True
            self.info = info("cpu")
            self.backend_report.update(
                used="cpu",
                reason=f"DirectML did not verify (parity {parity:.1f} dB, stray nodes {stray})",
            )
            return cpu
        self._close()
        self._open("directml")
        self._verified = True
        return gpu

    def separate(self, segment: Audio) -> dict[str, Audio]:
        if segment.shape != (2, SEGMENT):
            raise ValueError(f"segment is {segment.shape}, expected {(2, SEGMENT)}")
        mix = np.ascontiguousarray(segment, dtype=np.float32)
        if self._verified:
            self._model = None
            stems = self._run(mix)
        elif float(np.sqrt(np.mean(np.square(mix, dtype=np.float64)))) < _SILENT_RMS:
            # Silence cannot show a numerical difference: the check waits for audible audio.
            stems = self._run(mix)
        else:
            stems = self._verify(mix)
        return {name: stems[i] for i, name in enumerate(SOURCES)}

    def close(self) -> None:
        self._close()


def _snr(reference: NDArray[np.float32], estimate: NDArray[np.float32]) -> float:
    r = reference.astype(np.float64)
    error = float(np.sum((r - estimate) ** 2))
    signal = float(np.sum(r**2))
    if error <= 1e-20:
        return float("inf")
    return 10.0 * float(np.log10(max(signal, 1e-20) / error))
