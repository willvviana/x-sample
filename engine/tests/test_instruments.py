"""Optional instrument renderers (ADR-0033): selection, fallback, checks, the dry-render room."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from xsample.audio import effects
from xsample.config import default_data_dir
from xsample.generation import compose_job, composer, instruments, runtime

RATE = 48000


def test_nothing_optional_is_assumed_installed(tmp_path: Path) -> None:
    paths = instruments.InstrumentPaths(tmp_path)
    assert instruments.available(paths) == {"soundfont": True, "salamander": False}
    assert "not installed" in (instruments.problem(paths, "salamander") or "")
    assert instruments.choose("piano", {}, paths) == ("soundfont", None)
    renderer, why = instruments.choose("piano", {"piano": "salamander"}, paths)
    assert renderer == "soundfont" and why and "not installed" in why
    renderer, why = instruments.choose("violin", {"violin": "salamander"}, paths)
    assert renderer == "soundfont" and why == "salamander has no violin"


def test_a_missing_renderer_falls_back_and_the_take_says_so(tmp_path: Path) -> None:
    score = {"renderers": {"piano": "salamander"}, "decisions": []}
    part = {"slug": "piano", "name": "Piano"}
    chosen = compose_job.pick_renderer(part, score, runtime.Paths(tmp_path), lambda: None)
    assert chosen == "soundfont"
    assert any("instead of salamander" in d for d in score["decisions"])
    assert compose_job.renderer_model([{"renderer": "soundfont"}]) == {}
    model = compose_job.renderer_model([{"renderer": "salamander"}])
    assert "CC-BY 3.0" in model["instruments"]["salamander"]["library_license"]


def test_the_manifest_pin_is_order_independent_and_exact() -> None:
    rows: list[list[object]] = [["b.flac", 2, "bb"], ["a.sfz", 1, "aa"]]
    text = instruments.manifest_text(rows)
    assert text == "a.sfz\t1\taa\nb.flac\t2\tbb\n"
    assert text == instruments.manifest_text(list(reversed(rows)))


def test_the_room_in_blocks_equals_the_whole_file_reverb(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    x = np.zeros((RATE * 5, 2), np.float32)
    for k in range(12):  # a few decaying clicks spread over the file
        s = int(k * 0.4 * RATE)
        x[s : s + 2000] += rng.standard_normal((2000, 2)) * np.linspace(0.3, 0, 2000)[:, None]
    src, dst = tmp_path / "dry.wav", tmp_path / "wet.wav"
    sf.write(src, x, RATE, subtype="FLOAT")
    compose_job.room(src, dst, RATE, 0.72, 0.25, seconds=0.7)  # many blocks
    got, _ = sf.read(dst, dtype="float32", always_2d=True)
    whole = x + effects.reverberate(x, RATE, {"size": 0.72, "mix": 0.25})
    assert got.shape == x.shape
    assert float(np.max(np.abs(got - whole))) < 1e-4


def test_the_reverb_send_maps_like_fluidsynth() -> None:
    reverb = {"room-size": 0.72, "level": 0.55}
    assert compose_job.sfizz_reverb_mix({"reverb_send": 127}, reverb) == 0.55
    assert compose_job.sfizz_reverb_mix({"reverb_send": 0}, reverb) == 0.0


def test_a_composition_cannot_ask_for_an_uninstalled_piano(
    client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runtime, "arranger_problem", lambda paths: None)
    r = client.post("/api/projects", headers=auth, json={"name": "Pianos", "sample_rate": RATE})
    assert r.status_code == 200
    body = {"description": "a calm ballad", "instruments": ["piano", "violin"],
            "renderers": {"piano": "salamander"}}  # fmt: skip
    r = client.post("/api/project/compositions", headers=auth, json=body)
    assert r.status_code == 409 and "not installed" in r.json()["detail"]
    body["renderers"] = {"violin": "salamander"}
    assert client.post("/api/project/compositions", headers=auth, json=body).status_code == 422
    caps = client.get("/api/generation/capabilities", headers=auth).json()
    salamander = next(e for e in caps["engines"] if e["id"] == "salamander")
    assert not salamander["available"] and "CC-BY 3.0" in salamander["license"]


INSTALLED = instruments.problem(instruments.InstrumentPaths(default_data_dir()), "salamander")


@pytest.mark.generation
@pytest.mark.skipif(INSTALLED is not None, reason=str(INSTALLED))
def test_salamander_renders_a_phrased_piano(tmp_path: Path) -> None:
    data = default_data_dir()
    instruments.verify(instruments.InstrumentPaths(data), "salamander", lambda: None)
    spec = composer.Spec(title="t", style="ballad", bpm=70.0, tonic=2, mode="major",
                         duration_s=12.0, instruments=("piano",), seed=3)  # fmt: skip
    score = composer.compose(spec)
    compose_job.apply_performance(score)
    part = score["parts"][0]
    file, gain = compose_job.render_part(part, score, runtime.Paths(data), RATE,
                                         tmp_path / "p.mid", tmp_path, lambda: False,
                                         "salamander")  # fmt: skip
    x, rate = sf.read(file, dtype="float32", always_2d=True)
    assert rate == RATE and x.shape[1] == 2
    assert len(x) / RATE >= score["total_s"]  # rings out past the end like FluidSynth
    assert 0.01 < float(np.abs(x).max()) < 0.999 and abs(gain) < 30
