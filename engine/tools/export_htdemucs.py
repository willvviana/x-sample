"""Export the HTDemucs network to ONNX. RESEARCH EVALUATION ONLY (docs/SEPARATION_EVAL_PROTOCOL.md).

The weights' license is unresolved (the code is MIT, the weights are not covered by it). The
owner approved research-only local evaluation on 2026-11-13. Nothing made from these weights
may be published; the engine blocks that in code.

Not part of the engine environment: torch and demucs are needed only here. Run it offline in
an isolated temporary venv (hash-pinned packages, see the protocol), with a folder that holds
the verified checkpoint `955717e8-8726e21a.th`:

    <tmp>/.venv/Scripts/python.exe -I -X utf8 tools/export_htdemucs.py <checkpoint_dir> <out_dir>

What is exported is the network between the spectrogram and the masks: inputs are one stereo
segment and its complex-as-channels spectrogram, outputs are the spectrogram branch and the
waveform branch for each stem. The STFT before and the inverse STFT after are done in NumPy by
`xsample.separation.htdemucs`, because complex STFT operators are not usable on DirectML.

`reference.npz` holds a generated segment and PyTorch's own output for it (the complete
upstream forward, STFT included), so the engine can check the whole chain against upstream.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from demucs.htdemucs import HTDemucs
from demucs.pretrained import get_model
from einops import rearrange

SIGNATURE = "955717e8"
CHECKPOINT = "955717e8-8726e21a.th"
CHECKPOINT_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
OPSET = 17


class Core(torch.nn.Module):
    """HTDemucs.forward without `_spec`, `_mask` and `_ispec` (same statements, same order)."""

    def __init__(self, model: HTDemucs) -> None:
        super().__init__()
        self.m = model

    def forward(self, mix: torch.Tensor, mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.m
        length = mix.shape[-1]
        x = mag
        B, _C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                _b, _c, f, _t = x.shape
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, length)
        xt = xt * stdt[:, None] + meant[:, None]
        return x, xt


def test_signal(length: int, sample_rate: int) -> np.ndarray:
    """A deterministic stereo segment with tones, a decaying noise burst train and a bass line."""
    rng = np.random.default_rng(20261113)
    t = np.arange(length) / sample_rate
    left = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 659.3 * t)
    right = 0.2 * np.sin(2 * np.pi * 277.2 * t) + 0.1 * np.sin(2 * np.pi * 880 * t)
    bass = 0.25 * np.sin(2 * np.pi * 55 * t)
    burst = rng.standard_normal(length) * np.exp(-((t * 2) % 1.0) * 30) * 0.3
    return np.stack([left + bass + burst, right + bass + 0.8 * burst]).astype(np.float32)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    repo, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    digest = hashlib.sha256((repo / CHECKPOINT).read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        print(f"checkpoint hash mismatch: {digest}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    model = get_model(SIGNATURE, repo=repo)
    if not isinstance(model, HTDemucs):
        model = model.models[0]  # a bag of one
    model.eval()
    assert model.cac and model.use_train_segment and not model.training
    length = int(model.segment * model.samplerate)
    torch.manual_seed(0)
    # The native attention fast path has no ONNX symbolic; the plain path gives the same numbers
    # (checked below against the reference, which is computed before this switch matters).
    torch.backends.mha.set_fastpath_enabled(False)

    mix = torch.from_numpy(test_signal(length, model.samplerate))[None]
    with torch.no_grad():
        reference = model(mix)
        mag = model._magnitude(model._spec(mix))
        core = Core(model)
        x, xt = core(mix, mag)
        # The split must be the upstream forward: same numbers once the outer steps are redone.
        rebuilt = xt + model._ispec(model._mask(None, x), length)
    split_error = float((rebuilt - reference).abs().max())
    print(f"core vs upstream forward, max abs difference: {split_error:.3e}")
    if split_error > 1e-5:
        return 1

    onnx_path = out_dir / "htdemucs-core.onnx"
    exporter = "torchscript"
    with torch.no_grad():
        try:
            torch.onnx.export(
                core,
                (mix, mag),
                str(onnx_path),
                input_names=["mix", "mag"],
                output_names=["spec", "wave"],
                opset_version=OPSET,
                dynamo=False,
                do_constant_folding=True,
            )
        except Exception as exc:
            print(f"TorchScript exporter failed ({type(exc).__name__}: {exc}); trying torch.export")
            exporter = "dynamo"
            program = torch.onnx.export(
                core,
                (mix, mag),
                input_names=["mix", "mag"],
                output_names=["spec", "wave"],
                dynamo=True,
                external_data=False,
            )
            program.save(str(onnx_path))

    np.savez(
        out_dir / "reference.npz",
        mix=mix[0].numpy(),
        stems=reference[0].numpy(),
        mag=mag[0].numpy(),
        spec=x[0].numpy(),
        wave=xt[0].numpy(),
    )
    meta = {
        "model": "htdemucs",
        "signature": SIGNATURE,
        "checkpoint_sha256": digest,
        "sources": list(model.sources),
        "sample_rate": model.samplerate,
        "channels": model.audio_channels,
        "segment_samples": length,
        "nfft": model.nfft,
        "hop_length": model.hop_length,
        "exporter": exporter,
        "opset": OPSET,
        "torch": torch.__version__,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "onnx_bytes": onnx_path.stat().st_size,
        "license": "weights unresolved; research evaluation only (owner decision 2026-11-13)",
    }
    (out_dir / "htdemucs-core.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
