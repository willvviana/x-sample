"""CREMA chord model (experimental): HCQT front-end parity, class mapping, decoding, model
loading and pinning, chunked inference, cancellation, DSP fallback, cache keys and the
engine setting that enables it.

Golden values come from the research implementation (pumpp 0.6.0 HCQTMag over librosa
0.10.2.post1; tools/hcqt_reference.py) and from the float64 NumPy evaluation of the Keras
weights (tools/export_crema.py `reference`), computed once in an isolated environment; the
engine depends on neither. Most tests use a tiny ONNX model with the same signature; tests
marked "real model" use the installed export and are skipped without it.
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from tests.analysis_fixtures import Spec, render
from tests.audio_fixtures import write_wav
from tests.conftest import BASE_URL, wait_for_job
from xsample.analysis import chord_model as cm
from xsample.analysis import hcqt
from xsample.analysis.harmony import CHORD_LABELS, analyze_harmony, model_chords
from xsample.analysis.run import AnalysisCancelledError, analyze_file, cache_key
from xsample.api.app import create_app
from xsample.config import EngineSettings, default_data_dir
from xsample.runtime.registry import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools

from hcqt_reference import signal

REAL_MODELS = default_data_dir() / "models"
real_model = pytest.mark.skipif(
    not cm.installed(REAL_MODELS), reason="CREMA chord export is not installed"
)


# --- front end -------------------------------------------------------------------------------


def test_plan_follows_librosa_multirate_schedule() -> None:
    plan = hcqt.plan()
    # Early downsampling: twice for harmonic 1 (top octave at 11.025 kHz), once for
    # harmonic 2 (22.05 kHz); then one stage per octave. One 1024-point FFT everywhere.
    assert sorted(plan.stage_rows) == [1, 2, 3, 4, 5, 6, 7]
    assert [(h, sl.start) for h, sl, _ in plan.stage_rows[1]] == [(1, 180)]
    assert [(h, sl.start) for h, sl, _ in plan.stage_rows[2]] == [(0, 180), (1, 144)]
    assert [(h, sl.start) for h, sl, _ in plan.stage_rows[7]] == [(0, 0)]
    assert set(plan.n_fft.values()) == {1024}


def test_hcqt_matches_the_research_front_end() -> None:
    x = hcqt.hcqt(signal())
    assert x.shape == (32, 216, 2) and x.dtype == np.float32
    # Four strongest bins per frame/harmonic from pumpp + librosa (tools/hcqt_reference.py).
    golden = {
        (8, 0): [(108, -0.759), (120, -1.76), (129, -2.518), (109, -6.73)],
        (8, 1): [(72, -0.759), (84, -1.76), (93, -2.518), (73, -6.73)],
        (24, 0): [(99, -0.001), (108, -0.758), (120, -1.76), (100, -5.983)],
        (24, 1): [(63, -0.001), (72, -0.758), (84, -1.76), (64, -5.983)],
    }
    for (frame, h), peaks in golden.items():
        top = np.argsort(-x[frame, :, h])[:4]
        assert [int(b) for b in top] == [b for b, _ in peaks]
        for b, value in peaks:
            assert x[frame, b, h] == pytest.approx(value, abs=0.02)
    assert float(x.mean()) == pytest.approx(-58.3624, abs=0.05)
    assert float(x.min()) == -80.0 and float(x.max()) == 0.0


@pytest.mark.parametrize("chunk", [777, 4096, 65536, 10**7])
def test_hcqt_streams_independently_of_chunk_size(chunk: int) -> None:
    y = signal()
    want = hcqt.hcqt(y, chunk=len(y))
    got = hcqt.hcqt(y, chunk=chunk)
    assert got.shape == want.shape
    assert float(np.max(np.abs(got - want))) < 1e-3


def test_hcqt_of_tiny_inputs() -> None:
    assert hcqt.hcqt(np.zeros(0, np.float32)).shape == (0, 216, 2)
    assert hcqt.hcqt(np.zeros(4095, np.float32)).shape == (0, 216, 2)
    silent = hcqt.hcqt(np.zeros(44100, np.float32))
    assert silent.shape == (10, 216, 2) and np.all(np.isfinite(silent))


def test_hcqt_memory_does_not_grow_with_duration() -> None:
    """Streamed: only frame-rate magnitudes are kept (~19 MiB per 10 min)."""
    rng = np.random.default_rng(1)
    block = (0.1 * rng.standard_normal(65536)).astype(np.float32)
    peaks = {}
    for minutes in (1, 10):
        tracemalloc.start()
        stream = hcqt.HCQTStream()
        for _ in range(int(minutes * 60 * 44100 / 65536)):
            stream.push(block)
        x = stream.finish()
        peaks[minutes] = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        assert len(x) == int(minutes * 60 * 44100 / 65536) * 65536 // 4096
    # Growth is the frame-rate output only (2 x 216 bins x float32 + per-octave magnitudes).
    assert peaks[10] - peaks[1] < 60, peaks
    assert peaks[10] < 120, peaks


# --- classes, mapping and decoding -----------------------------------------------------------


def test_classes_follow_the_model_encoder() -> None:
    assert len(cm.CLASSES) == 170
    assert cm.CLASSES[:2] == ("A#:7", "A#:aug") and cm.CLASSES[-2:] == ("N", "X")
    assert list(cm.CLASSES) == sorted(cm.CLASSES)
    assert cm.STATES[:-1] == tuple(CHORD_LABELS) and cm.STATES[-1] is None


def test_mapping_merges_compatible_qualities_and_drops_the_rest() -> None:
    m = cm.MAPPING
    assert m.shape == (170, 61)
    state = {label: i for i, label in enumerate(cm.STATES)}
    for name, target in (
        ("C:maj", (0, "maj")),
        ("C:maj6", (0, "maj")),
        ("A:min6", (9, "min")),
        ("A:minmaj7", (9, "min")),
        ("G:7", (7, "7")),
        ("D#:maj7", (3, "maj7")),
        ("F#:min7", (6, "min7")),
        ("N", None),
    ):
        assert m[cm.CLASSES.index(name), state[target]] == 1.0
    for name in ("C:dim", "C:aug", "C:sus4", "C:hdim7", "C:dim7", "C:sus2", "X"):
        assert m[cm.CLASSES.index(name)].sum() == 0.0


def test_map_output_renormalises_and_spreads_unusable_frames() -> None:
    tag = np.zeros((2, 170), np.float32)
    tag[0, cm.CLASSES.index("C:maj")] = 0.3
    tag[0, cm.CLASSES.index("C:dim")] = 0.7
    tag[1, cm.CLASSES.index("B:dim")] = 1.0
    out = cm.map_output(tag, np.zeros((2, 13), np.float32), np.zeros((2, 12), np.float32))
    assert out.states[0, cm.STATES.index((0, "maj"))] == pytest.approx(1.0)
    assert np.allclose(out.states[1], 1 / 61)


def _model(labels: list[tuple[int, str] | None], frames_per: int = 11) -> cm.ChordModelOutput:
    states = np.full((len(labels) * frames_per, 61), 0.01, np.float32)
    bass = np.zeros((len(states), 13), np.float32)
    for i, label in enumerate(labels):
        s = slice(i * frames_per, (i + 1) * frames_per)
        states[s, cm.STATES.index(label)] = 1.0
        bass[s, label[0] if label else 12] = 1.0
    states /= states.sum(axis=1, keepdims=True)
    return cm.ChordModelOutput(states, bass, np.zeros((len(states), 12), np.float32))


def test_decoders_follow_the_frames_and_viterbi_removes_short_blips() -> None:
    model = _model([(0, "maj"), (9, "min"), (5, "maj7")])
    duration = len(model.states) * cm.FRAME_S
    beats = np.arange(0.0, duration, 0.5)
    for method in ("frame", "beat", "beat-viterbi"):
        segs = cm.decode(model, beats, duration, method, 0.7)
        assert [cm.STATES[s.state] for s in segs] == [(0, "maj"), (9, "min"), (5, "maj7")]
        assert segs[0].start == 0.0 and segs[-1].end == pytest.approx(duration)
        assert all(a.end == pytest.approx(b.start) for a, b in itertools.pairwise(segs))
    # One frame of noise inside a held chord: frame argmax keeps it, beat decoding does not.
    noisy = _model([(0, "maj")] * 3)
    noisy.states[16] = 0.0
    noisy.states[16, cm.STATES.index((2, "min"))] = 1.0
    d = len(noisy.states) * cm.FRAME_S
    assert len(cm.decode(noisy, np.arange(0.0, d, 0.5), d, "frame")) == 3
    assert len(cm.decode(noisy, np.arange(0.0, d, 0.5), d, "beat-viterbi", 0.7)) == 1
    with pytest.raises(ValueError, match="unknown decoding"):
        cm.decode(noisy, beats, d, "nope")
    assert cm.decode(cm.map_output(*(np.zeros((0, n), np.float32) for n in (170, 13, 12))),
                     beats, 0.0) == []  # fmt: skip


def test_bass_reports_inversions_only_for_chord_tones() -> None:
    model = _model([(0, "maj"), (0, "maj")])
    model.bass[:11] = 0.0
    model.bass[:11, 4] = 1.0  # E under C major: first inversion
    model.bass[11:] = 0.0
    model.bass[11:, 2] = 1.0  # D under C major: not a chord tone, reported as root position
    d = len(model.states) * cm.FRAME_S
    segs = cm.decode(model, np.zeros(0), d, "frame")
    assert [(s.state, s.bass) for s in segs] == [(0, 4), (0, 0)]
    assert segs[0].end == pytest.approx(11 * cm.FRAME_S)


def test_model_chords_feed_harmony_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from xsample.analysis import harmony
    from xsample.analysis.dsp import FeatureExtractor

    y, truth = render(Spec(bpm=120, key_root=9, minor=True))
    fx = FeatureExtractor()
    fx.push(y)
    features = fx.finish()
    seconds = features.duration_samples / 22050
    n = int(seconds / cm.FRAME_S) + 1
    # A model that hears A minor throughout, with A-minor pitch activations.
    model = _model([(9, "min")], frames_per=n)
    model.pitch[:, [9, 0, 4]] = 1.0
    h = analyze_harmony(features, truth.beats, truth.downbeats, [], model=model)
    assert [c.label for c in h.chords] == ["Am"]
    assert h.key_candidates[0].label == "A minor"
    monkeypatch.setattr(harmony, "MODEL_KEY_EVIDENCE", "chords+pitch")
    h2 = analyze_harmony(features, truth.beats, truth.downbeats, [], model=model)
    assert h2.key_candidates[0].label == "A minor"
    chords = model_chords(model, np.asarray(truth.beats), seconds, "frame")
    assert len(chords) == 1 and chords[0].quality == "min"


# --- model file, session, chunking -----------------------------------------------------------


def tiny_model() -> bytes:
    """cqt_mag (T, 216, 2) -> per frame: tag = softmax(mean over bins of each harmonic @ W),
    pitch = sigmoid, root/bass = softmax of fixed projections; same names and shapes."""
    rng = np.random.default_rng(0)
    nodes = [
        helper.make_node("ReduceMean", ["cqt_mag"], ["m"], axes=[1], keepdims=0),  # (T, 2)
        helper.make_node("MatMul", ["m", "w_tag"], ["l_tag"]),
        helper.make_node("Softmax", ["l_tag"], ["chord_tag"], axis=-1),
        helper.make_node("MatMul", ["m", "w_pitch"], ["l_pitch"]),
        helper.make_node("Sigmoid", ["l_pitch"], ["chord_pitch"]),
        helper.make_node("MatMul", ["m", "w_root"], ["l_root"]),
        helper.make_node("Softmax", ["l_root"], ["chord_root"], axis=-1),
        helper.make_node("MatMul", ["m", "w_bass"], ["l_bass"]),
        helper.make_node("Softmax", ["l_bass"], ["chord_bass"], axis=-1),
    ]
    inits = [
        helper.make_tensor(name, TensorProto.FLOAT, [2, n], 0.05 * rng.standard_normal(2 * n))
        for name, n in (("w_tag", 170), ("w_pitch", 12), ("w_root", 13), ("w_bass", 13))
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_crema",
        [helper.make_tensor_value_info("cqt_mag", TensorProto.FLOAT, ["T", 216, 2])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, ["T", n])
            for name, n in (
                ("chord_tag", 170),
                ("chord_pitch", 12),
                ("chord_root", 13),
                ("chord_bass", 13),
            )
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model.SerializeToString()


@pytest.fixture
def tiny_crema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    models = tmp_path / "models"
    path = cm.model_file(models)
    path.parent.mkdir(parents=True)
    path.write_bytes(tiny_model())
    monkeypatch.setattr(cm, "PINNED", (sha256_file(path), path.stat().st_size))
    cm._INSTALLED.clear()
    return models


def test_installed_and_load_verify_the_pin(tiny_crema: Path) -> None:
    assert cm.installed(tiny_crema)
    path = cm.model_file(tiny_crema)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="pinned SHA-256"):
        cm.ChordRecognizer(tiny_crema)
    cm._INSTALLED.clear()
    assert not cm.installed(tiny_crema)
    path.unlink()
    assert not cm.installed(tiny_crema)


def test_identity_tracks_model_and_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    base = cm.identity()
    assert base.startswith(f"{cm.MODEL_ID}:{cm.PINNED[0][:16]}:")
    monkeypatch.setattr(cm, "STAY", cm.STAY + 0.01)
    assert cm.identity() != base
    monkeypatch.setattr(cm, "STAY", cm.STAY - 0.01)
    monkeypatch.setattr(cm, "DECODING", "frame")
    assert cm.identity() != base


def test_chunked_inference_progress_and_cancellation(
    tiny_crema: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(2)
    x = (-40 + 10 * rng.standard_normal((1000, 216, 2))).astype(np.float32)
    model = cm.ChordRecognizer(tiny_crema)
    whole = model.predict(x)
    monkeypatch.setattr(cm, "CHUNK_FRAMES", 128)
    monkeypatch.setattr(cm, "CONTEXT_FRAMES", 16)
    seen: list[float] = []
    chunked = model.predict(x, progress=seen.append)
    # The tiny model has no temporal context, so chunking must be exact.
    assert np.array_equal(whole.states, chunked.states)
    assert np.array_equal(whole.bass, chunked.bass) and np.array_equal(whole.pitch, chunked.pitch)
    assert len(seen) == 8 and seen[-1] == 1.0 and seen == sorted(seen)
    with pytest.raises(cm.ChordModelCancelledError):
        model.predict(x, cancelled=lambda: True)
    model.close()


# --- analysis integration --------------------------------------------------------------------


def _decoder(y22: np.ndarray, y44: np.ndarray) -> Any:
    def decode(_p: Path, **kw: Any) -> Iterator[np.ndarray]:
        y = y44 if kw["sample_rate"] == hcqt.SAMPLE_RATE else y22
        for i in range(0, len(y), kw["chunk_frames"]):
            yield y[i : i + kw["chunk_frames"], None]

    return decode


def _upsample(y: np.ndarray) -> np.ndarray:
    return np.repeat(y, 2).astype(np.float32)  # only the decode path matters here


def test_analyze_file_uses_the_model_keys_the_cache_and_falls_back(tiny_crema: Path) -> None:
    y22, _ = render(Spec(bpm=120, key_root=0))
    common: dict[str, Any] = {
        "source_id": "src_0123456789ab",
        "media_sha256": "0" * 64,
        "sample_rate": 22050,
        "frames": len(y22),
        "progress": lambda f, m: None,
        "cancelled": lambda: False,
        "decode": _decoder(y22, _upsample(y22)),
    }
    plain = analyze_file(Path("x.wav"), **common)
    modelled = analyze_file(Path("x.wav"), chord_model_dir=tiny_crema, **common)
    rec = modelled.chord_recognizer
    assert plain.chord_recognizer.method == "dsp" and plain.timings.chord_model_s == 0.0
    assert rec.method == "model" and rec.backend == "cpu" and rec.experimental
    assert rec.model_sha256 == cm.PINNED[0] and "BSD-2-Clause" in (rec.license or "")
    assert rec.decoding == cm.decoding_label() and rec.notes == []
    assert modelled.timings.chord_model_s > 0
    assert modelled.backend == "cpu"
    assert modelled.cache_key == cache_key("0" * 64, None, None, cm.identity())
    assert plain.cache_key == cache_key("0" * 64) != modelled.cache_key
    chords = modelled.harmony.chords
    assert chords and chords[0].start == 0 and chords[-1].end == len(y22)
    assert all(a.end == b.start for a, b in itertools.pairwise(chords))
    # Everything but chords and key stays DSP.
    assert modelled.rhythm.beats == plain.rhythm.beats
    assert modelled.harmony.melody_notes == plain.harmony.melody_notes

    # A broken install: DSP chords with a note; the key is the request's (model) cache key.
    broken = analyze_file(Path("x.wav"), chord_model_dir=tiny_crema / "nope", **common)
    assert broken.chord_recognizer.method == "dsp"
    assert "could not be loaded" in broken.chord_recognizer.notes[0]
    assert broken.harmony.chords == plain.harmony.chords

    short = analyze_file(
        Path("x.wav"),
        chord_model_dir=tiny_crema,
        # The 44.1 kHz read is shorter than one HCQT hop (4096 samples).
        **{**common, "frames": 11025, "decode": _decoder(y22[:11025], _upsample(y22[:2000]))},
    )
    assert short.chord_recognizer.method == "dsp" and "Too short" in short.chord_recognizer.notes[0]

    calls = {"n": 0}

    def cancel_during_model() -> bool:
        calls["n"] += 1
        return calls["n"] > len(y22) // 65536 + 8

    with pytest.raises(AnalysisCancelledError):
        analyze_file(
            Path("x.wav"),
            chord_model_dir=tiny_crema,
            **{**common, "cancelled": cancel_during_model},
        )


def _wav(path: Path) -> Path:
    y, _ = render(Spec(bpm=110, key_root=2, bars=4))
    write_wav(path, y, 22050)
    return path


def _analyse(client: TestClient, auth: dict[str, str], tmp_path: Path) -> dict[str, Any]:
    r = client.post("/api/projects", headers=auth, json={"name": "Chords", "sample_rate": 44100})
    assert r.status_code == 200, r.text
    wav = _wav(tmp_path / "groove.wav")
    r = client.post(
        "/api/project/import",
        headers=auth,
        params={"filename": wav.name},
        content=wav.read_bytes(),
    )
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    source = client.get("/api/project", headers=auth).json()["sources"][0]
    url = f"/api/project/sources/{source['id']}/analysis"
    view = client.post(url, headers=auth, json={}).json()
    job = wait_for_job(client, view["job"]["id"], auth, timeout=120)
    assert job["state"] == "succeeded", job
    return {"job": job, "view": client.get(url, headers=auth).json()}


@pytest.mark.parametrize("engine", ["dsp", "crema"])
def test_engine_setting_selects_the_recognizer(
    settings: EngineSettings,
    auth: dict[str, str],
    tmp_path: Path,
    engine: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model is requested only when enabled and installed. Workers verify the real pin,
    so the tiny file installed here is rejected there and the result says DSP was used."""
    path = cm.model_file(settings.models_dir)
    path.parent.mkdir(parents=True)
    path.write_bytes(tiny_model())
    monkeypatch.setattr(cm, "PINNED", (sha256_file(path), path.stat().st_size))
    cm._INSTALLED.clear()
    app = create_app(replace(settings, chord_engine=engine))  # type: ignore[arg-type]
    with TestClient(app, base_url=BASE_URL) as client:
        out = _analyse(client, auth, tmp_path)
    params, rec = out["job"]["params"], out["job"]["result"]["chord_recognizer"]
    if engine == "dsp":
        assert params.get("chord_model_dir") is None, params
        assert rec["method"] == "dsp" and rec["notes"] == [], rec
        assert out["view"]["status"] == "ready"
    else:
        assert params["chord_model_dir"] == str(settings.models_dir)
        assert rec["method"] == "dsp" and "could not be loaded" in rec["notes"][0]


# --- real model (skipped unless installed) ---------------------------------------------------


@real_model
def test_real_model_matches_the_keras_reference() -> None:
    x = hcqt.hcqt(signal())
    model = cm.ChordRecognizer(REAL_MODELS)
    session = model._session
    tag = np.asarray(session.run({"cqt_mag": x})[0])
    model.close()
    # Top classes of the float64 Keras-semantics reference (tools/export_crema.py) on the
    # research front end; the NumPy front end differs by < 0.1 dB above -20 dB.
    for frame, name, prob in (
        (4, "C:maj", 0.9151),
        (8, "C:maj", 0.91494),
        (12, "C:maj", 0.89835),
        (20, "A:min", 0.54326),
        (24, "A:min", 0.59871),
        (28, "A:min", 0.55685),
    ):
        assert cm.CLASSES[int(tag[frame].argmax())] == name
        assert float(tag[frame].max()) == pytest.approx(prob, abs=0.01)


@real_model
def test_real_model_chunking_matches_whole_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunks with production-sized context agree with one whole-sequence run. On 80 min of
    real evaluation audio the production chunking agreed on 99.65 % of frames (chord_model);
    this signal's A minor half is ambiguous to the model (p ~0.55), so it flips more often."""
    rng = np.random.default_rng(5)
    y = np.concatenate([signal()] * 180)
    x = hcqt.hcqt((y + 0.01 * rng.standard_normal(len(y))).astype(np.float32))
    model = cm.ChordRecognizer(REAL_MODELS)
    monkeypatch.setattr(cm, "CHUNK_FRAMES", 10**6)
    whole = model.predict(x)
    monkeypatch.setattr(cm, "CHUNK_FRAMES", 2048)
    chunked = model.predict(x)
    model.close()
    agree = float(np.mean(whole.states.argmax(1) == chunked.states.argmax(1)))
    assert agree > 0.98, agree


@real_model
def test_real_model_ten_minutes_cpu_time_and_memory() -> None:
    """Front end + model for 10 min of audio on CPU (measured: ~2.5 s, flat memory)."""
    rng = np.random.default_rng(6)
    block = np.concatenate([signal()] * 8)
    block = (block + 0.01 * rng.standard_normal(len(block))).astype(np.float32)
    total = 600 * hcqt.SAMPLE_RATE
    model = cm.ChordRecognizer(REAL_MODELS)
    tracemalloc.start()
    t0 = time.perf_counter()
    stream = hcqt.HCQTStream()
    for i in range(0, total, len(block)):
        stream.push(block[: min(len(block), total - i)])
    x = stream.finish()
    t1 = time.perf_counter()
    out = model.predict(x)
    t2 = time.perf_counter()
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    model.close()
    assert len(out.states) == len(x) == total // hcqt.HOP
    assert t1 - t0 < 30 and t2 - t1 < 30, (t1 - t0, t2 - t1)
    assert peak < 200, peak
