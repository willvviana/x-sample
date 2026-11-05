"""Build the ONNX graph of the CREMA chord model (bmcfee/crema d46b867, BSD-2-Clause) from its
Keras 2.2.2 HDF5 weights, without TensorFlow.

Not part of the engine environment: h5py and onnx are needed only here. Run it in an
isolated, temporary virtual environment on `crema/models/chord/pump_v1/model.h5` from
https://github.com/bmcfee/crema at commit d46b867 (downloaded with approval, SHA-256
MODEL_H5_SHA256; TensorFlow is not needed and its DLLs are blocked by Application Control on
the reference machine):

    uv venv --python 3.11 <tmp>/.venv
    uv pip install --python <tmp>/.venv/Scripts/python.exe h5py==3.16.0 onnx==1.16.2 "numpy<2"
    <tmp>/.venv/Scripts/python.exe -I tools/export_crema.py model.h5 <out_dir> [fixture.npz ...]

Then install with `uv run python tools/install_crema.py <out_dir>`. The export is
deterministic; its SHA-256 must equal chord_model.PINNED.

Each layer follows Keras 2.2 inference semantics: BatchNormalization with eps 1e-3; Conv2D
channels_last with 'same' padding; GRU with reset_after=False, gate order z, r, h and
hard_sigmoid recurrent activation (ONNX HardSigmoid defaults alpha 0.2, beta 0.5 are equal);
Bidirectional concatenates [forward, backward]. The same network is also evaluated here in
float64 NumPy (`reference`), independently of ONNX: for every fixture .npz given (with an `x`
array of shape (T, 216, 2)), its outputs are added to the file as golden values for
tests/test_chord_model.py.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MODEL_H5_SHA256 = "08b80e5b648e743c89284e9bc0b12b993dad1129157a75e0de70e076b0b8a235"
FILE, OPSET = "crema_chord.onnx", 17
Weights = dict[str, dict[str, np.ndarray]]


def load_weights(path: Path) -> Weights:
    w: Weights = {}
    with h5py.File(path, "r") as f:
        g = f.get("model_weights", f)

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                parts = name.split("/")
                w.setdefault(parts[0], {})["/".join(parts[2:]).replace(":0", "")] = obj[()]

        g.visititems(visit)
    return w


# --- float64 NumPy reference ----------------------------------------------------------------


def _bn(x: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
    scale = p["gamma"] / np.sqrt(p["moving_variance"] + 1e-3)
    return (x - p["moving_mean"]) * scale + p["beta"]


def _gru(x: np.ndarray, k: np.ndarray, u: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    xs = x @ k + b
    h = np.zeros(n)
    out = np.empty((len(x), n))
    for t in range(len(x)):
        z = np.clip(0.2 * (xs[t, :n] + h @ u[:, :n]) + 0.5, 0, 1)
        r = np.clip(0.2 * (xs[t, n : 2 * n] + h @ u[:, n : 2 * n]) + 0.5, 0, 1)
        hh = np.tanh(xs[t, 2 * n :] + (r * h) @ u[:, 2 * n :])
        h = z * h + (1 - z) * hh
        out[t] = h
    return out


def _bigru(x: np.ndarray, p: dict[str, np.ndarray], fwd: str, bwd: str) -> np.ndarray:
    f = _gru(x, p[f"{fwd}/kernel"], p[f"{fwd}/recurrent_kernel"], p[f"{fwd}/bias"])
    b = _gru(x[::-1], p[f"{bwd}/kernel"], p[f"{bwd}/recurrent_kernel"], p[f"{bwd}/bias"])
    return np.concatenate([f, b[::-1]], axis=1)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def reference(w: Weights, x: np.ndarray) -> dict[str, np.ndarray]:
    h = _bn(x.astype(np.float64), w["batch_normalization_1"])
    k1 = w["conv2d_1"]["kernel"]  # (5, 5, 2, 1), cross-correlation, 'same'
    hp = np.pad(h, ((2, 2), (2, 2), (0, 0)))
    t, f = h.shape[:2]
    c = np.zeros((t, f, k1.shape[3]))
    for i in range(5):
        for j in range(5):
            c += hp[i : i + t, j : j + f, :] @ k1[i, j]
    h = _bn(np.maximum(c + w["conv2d_1"]["bias"], 0), w["batch_normalization_2"])
    k2 = w["conv2d_2"]["kernel"][0]  # (216, 1, 72)
    h = np.maximum(np.einsum("tfc,fco->to", h, k2) + w["conv2d_2"]["bias"], 0)
    h = _bn(h, w["batch_normalization_3"])
    h = _bigru(h, w["bidirectional_1"], "forward_gru_1", "backward_gru_1")
    h = _bn(h, w["batch_normalization_4"])
    h = _bigru(h, w["bidirectional_2"], "forward_gru_2", "backward_gru_2")

    def dense(name: str, inp: np.ndarray) -> np.ndarray:
        return inp @ w[name]["kernel"] + w[name]["bias"]

    pitch = 1 / (1 + np.exp(-dense("chord_pitch", h)))
    root = _softmax(dense("chord_root", h))
    bass = _softmax(dense("chord_bass", h))
    cat = _bn(np.concatenate([h, pitch, root, bass], axis=1), w["batch_normalization_5"])
    tag = _softmax(dense("chord_tag", cat))
    return {"chord_tag": tag, "chord_pitch": pitch, "chord_root": root, "chord_bass": bass}


# --- ONNX graph ------------------------------------------------------------------------------


def build(w: Weights) -> onnx.ModelProto:
    inits: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def const(name: str, value: np.ndarray) -> str:
        dtype = np.float32 if value.dtype.kind == "f" else value.dtype
        inits.append(numpy_helper.from_array(np.asarray(value, dtype), name))
        return name

    def node(op: str, inputs: list[str], output: str, **attrs: object) -> str:
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    def affine(x: str, name: str, p: dict[str, np.ndarray], shape: tuple[int, ...]) -> str:
        scale = p["gamma"] / np.sqrt(p["moving_variance"] + 1e-3)
        shift = p["beta"] - p["moving_mean"] * scale
        mul = node("Mul", [x, const(f"{name}_s", scale.reshape(shape))], f"{name}_mul")
        return node("Add", [mul, const(f"{name}_t", shift.reshape(shape))], f"{name}_out")

    def bn(x: str, layer: str) -> str:
        return affine(x, layer, w[layer], (-1,))

    def bigru(x: str, layer: str, fwd: str, bwd: str) -> str:
        p = w[layer]
        kernel = np.stack([p[f"{fwd}/kernel"].T, p[f"{bwd}/kernel"].T])  # (2, 3n, in)
        recurrent = np.stack([p[f"{fwd}/recurrent_kernel"].T, p[f"{bwd}/recurrent_kernel"].T])
        n = recurrent.shape[2]
        bias = np.stack([np.concatenate([p[f"{d}/bias"], np.zeros(3 * n)]) for d in (fwd, bwd)])
        y = node(
            "GRU",
            [
                x,
                const(f"{layer}_W", kernel),
                const(f"{layer}_R", recurrent),
                const(f"{layer}_B", bias),
            ],
            f"{layer}_Y",
            hidden_size=n,
            direction="bidirectional",
            linear_before_reset=0,
            # No activation_alpha/beta: ONNX Runtime consumes them only for parameterised
            # activations, so placeholders for Tanh would shift HardSigmoid's values.
            activations=["HardSigmoid", "Tanh", "HardSigmoid", "Tanh"],
        )  # (T, 2, 1, n)
        t = node("Transpose", [y], f"{layer}_T", perm=[0, 2, 1, 3])
        shape = const(f"{layer}_shape", np.array([0, 1, 2 * n], np.int64))
        return node("Reshape", [t, shape], f"{layer}_out")

    def dense(x: str, layer: str, act: str) -> str:
        p = w[layer]
        mm = node("MatMul", [x, const(f"{layer}_k", p["kernel"])], f"{layer}_mm")
        y = node("Add", [mm, const(f"{layer}_b", p["bias"])], f"{layer}_lin")
        if act == "softmax":
            return node("Softmax", [y], layer, axis=-1)
        return node("Sigmoid", [y], layer)

    h = bn("cqt_mag", "batch_normalization_1")  # (T, 216, 2)
    h = node("Unsqueeze", [h, const("axis0", np.array([0], np.int64))], "batch")
    h = node("Transpose", [h], "nchw", perm=[0, 3, 1, 2])  # (1, 2, T, 216)
    c1 = w["conv2d_1"]
    k1 = const("c1_w", c1["kernel"].transpose(3, 2, 0, 1))
    h = node("Conv", [h, k1, const("c1_b", c1["bias"])], "c1", pads=[2, 2, 2, 2])
    h = node("Relu", [h], "c1_relu")
    h = affine(h, "bn2", w["batch_normalization_2"], (1, 1, 1, 1))
    c2 = w["conv2d_2"]
    k2 = const("c2_w", c2["kernel"].transpose(3, 2, 0, 1))
    h = node("Conv", [h, k2, const("c2_b", c2["bias"])], "c2")  # (1, 72, T, 1)
    h = node("Relu", [h], "c2_relu")
    h = node("Squeeze", [h, const("axis3", np.array([3], np.int64))], "c2_sq")
    h = node("Transpose", [h], "seq", perm=[2, 0, 1])  # (T, 1, 72)
    h = bn(h, "batch_normalization_3")
    h = bigru(h, "bidirectional_1", "forward_gru_1", "backward_gru_1")
    h = bn(h, "batch_normalization_4")
    h = bigru(h, "bidirectional_2", "forward_gru_2", "backward_gru_2")  # (T, 1, 256)
    h = node("Squeeze", [h, const("axis1", np.array([1], np.int64))], "feat")
    pitch = dense(h, "chord_pitch", "sigmoid")
    root = dense(h, "chord_root", "softmax")
    bass = dense(h, "chord_bass", "softmax")
    cat = node("Concat", [h, pitch, root, bass], "cat", axis=-1)
    dense(bn(cat, "batch_normalization_5"), "chord_tag", "softmax")
    graph = helper.make_graph(
        nodes,
        "crema_chord_d46b867",
        [helper.make_tensor_value_info("cqt_mag", TensorProto.FLOAT, ["T", 216, 2])],
        [
            helper.make_tensor_value_info("chord_tag", TensorProto.FLOAT, ["T", 170]),
            helper.make_tensor_value_info("chord_pitch", TensorProto.FLOAT, ["T", 12]),
            helper.make_tensor_value_info("chord_root", TensorProto.FLOAT, ["T", 13]),
            helper.make_tensor_value_info("chord_bass", TensorProto.FLOAT, ["T", 13]),
        ],
        inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="x-sample crema export",
    )
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    h5, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    digest = hashlib.sha256(h5.read_bytes()).hexdigest()
    if digest != MODEL_H5_SHA256:
        raise SystemExit(f"model.h5 SHA-256 {digest} does not match {MODEL_H5_SHA256}")
    w = load_weights(h5)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / FILE
    onnx.save(build(w), target)
    data = target.read_bytes()
    print("saved", target, len(data), hashlib.sha256(data).hexdigest())
    for fixture in map(Path, sys.argv[3:]):
        with np.load(fixture) as f:
            arrays = dict(f)
        ref = reference(w, arrays["x"])
        arrays.update({k: v.astype(np.float32) for k, v in ref.items()})
        np.savez_compressed(fixture, **arrays)
        print("golden", fixture, {k: v.shape for k, v in ref.items()})


if __name__ == "__main__":
    main()
