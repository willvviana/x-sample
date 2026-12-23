"""Optional local ACE-Step Python worker. Run only inside its own installed environment."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    home = Path(sys.prefix).parent
    work = Path(sys.argv[1])
    os.environ.update(
        LOGURU_LEVEL="ERROR",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        GRADIO_ANALYTICS_ENABLED="False",
        OMP_NUM_THREADS="6",
        MKL_NUM_THREADS="6",
        HF_ENABLE_PARALLEL_LOADING="false",
    )
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/xsample/netguard.py"))[
        "install"
    ]()
    sys.path.insert(0, str(home))
    import torch

    torch.set_num_threads(6)
    from acestep.handler import AceStepHandler

    stem = len(sys.argv) > 2 and sys.argv[2] == "vocals"
    name = "cpu-vocals" if stem else "cpu-cover"
    model = "acestep-v15-base" if stem else "acestep-v15-turbo"
    # ACE-Music/Ace-Step1.5 @ 19671f4 and acestep-v15-base @ e432212.
    pins = {
        "Qwen3-Embedding-0.6B/model.safetensors": (
            "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
        ),
        "vae/diffusion_pytorch_model.safetensors": (
            "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0"
        ),
        f"{model}/model.safetensors": (
            "4177f600501a6d4bd81cadaa0abac557ffd15c54e5c8cb52053cdb24a0844d6b"
            if stem
            else "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7"
        ),
    }
    for relative, expected in pins.items():
        with (home / "checkpoints" / relative).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"ACE-Step checkpoint failed verification: {relative}")
    req = json.loads((work / f"{name}.json").read_text(encoding="utf8"))
    if stem:
        # The ACE-Step training template expects uppercase track identifiers.
        req.update(
            task_type="lego",
            instruction="Generate the VOCALS track based on the audio context:",
            guidance_scale=7.0,
            repainting_start=0.0,
            repainting_end=req["duration"],
        )
    seed = req.pop("seed")

    dit = AceStepHandler()
    _, ok = dit.initialize_service(project_root=str(home), config_path=model, device="cpu")
    if not ok:
        raise RuntimeError("Local ACE-Step initialization failed")
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    params = GenerationParams(
        **req,
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_language=False,
        inference_steps=32 if stem else 8,
    )
    config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
    result = generate_music(dit, None, params, config, save_dir=str(work))
    if not result.success or not result.audios:
        raise RuntimeError("Local ACE-Step CPU inference failed")
    Path(result.audios[0]["path"]).replace(work / f"{name}.wav")


if __name__ == "__main__":
    main()
