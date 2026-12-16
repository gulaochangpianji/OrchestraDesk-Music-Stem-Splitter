"""Convert shared weights and individual heads from MVSep Mega single-stem checkpoints.
Requires PyTorch >=2.6, onnx, numpy on build host only.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

torch.set_num_threads(2)
src = Path(sys.argv[1])
folder = Path(sys.argv[2])
folder.mkdir(exist_ok=True, parents=True)


def load(n):
    return {
        k: a.numpy()
        for k, a in torch.load(
            src / (n + ".ckpt"), map_location="cpu", weights_only=True
        ).items()
    }


base = load("mega")


def reset():
    global nodes, const
    nodes = []
    const = []


def c(a):
    a = np.asarray(a)
    name = "c" + str(len(const))
    const.append(nh.from_array(a, name))
    return op("Cast", name, to=T.FLOAT) if a.dtype == np.float16 else name


def op(name, *inp, N=1, **kw):
    out = ["v" + str(len(nodes)) + "_" + str(i) for i in range(N)]
    nodes.append(h.make_node(name, list(inp), out, **kw))
    return out[0] if N == 1 else out


def ms(name, *inp, **kw):
    return op(name, *inp, domain="com.microsoft", **kw)


def linear(x, k, W=base):
    y = op("MatMul", x, c(W[k + ".weight"].T))
    return op("Add", y, c(W[k + ".bias"])) if k + ".bias" in W else y


def norm(x, k):
    # L2 normalization scaled by sqrt(d), matching the trained network
    w = base[k + ".gamma"]
    n = op("ReduceL2", x, axes=[-1], keepdims=1)
    n = op("Max", n, c(np.float32(1.0e-12)))
    return op("Mul", op("Div", x, n), c(w.astype("f") * np.sqrt(np.float32(len(w)))))


def save(name, y, ish, osh):
    graph = h.make_graph(
        nodes,
        name,
        [h.make_tensor_value_info("x", T.FLOAT, ish)],
        [h.make_tensor_value_info(y, T.FLOAT, osh)],
        const,
    )
    a = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
        ir_version=9,
    )
    onnx.checker.check_model(a)
    onnx.save(a, folder / (name + ".onnx"))


def rv(x, shape):
    return op("Reshape", x, c(np.array(shape, dtype=np.int64)))


reset()
bands = [len(base["band_split.to_features.%d.0.gamma" % i]) for i in range(62)]
assert sum(bands) == 4100
parts = op("Split", "x", c(bands), axis=1, N=62)
bandout = []
for j, y in enumerate(parts):
    name = "band_split.to_features.%d." % j
    bandout.append(linear(norm(y, name + "0"), name + "1"))
save(
    "bands",
    rv(op("Concat", *bandout, axis=1), [-1, 62, 256]),
    ["T", 4100],
    ["T", 62, 256],
)
for i in range(12):
    for axis in range(2):
        reset()
        k = "layers.%d.%d.layers.0." % (i, axis)
        a = k + "0."
        f = k + "1.net."
        z = norm("x", a + "norm")
        q, k1, v = op("Split", linear(z, a + "to_qkv"), c([512] * 3), axis=-1, N=3)
        phase = (
            np.arange(1024, dtype="f")[:, None]
            * base[a + "rotary_embed.freqs"].astype("f")[None]
        )
        idx, cs, sn = c([0]), c(np.cos(phase)), c(np.sin(phase))

        def rot(t):
            return ms("RotaryEmbedding", t, idx, cs, sn, interleaved=1, num_heads=8)

        y = ms("MultiHeadAttention", rot(q), rot(k1), v, num_heads=8)
        gates = op("Sigmoid", linear(z, a + "to_gates"))
        y = op("Mul", rv(y, [0, 0, 8, 64]), rv(gates, [0, 0, 8, 1]))
        x = op("Add", "x", linear(rv(y, [0, 0, 512]), a + "to_out.0"))
        y = ms("Gelu", linear(norm(x, f + "0"), f + "1"))
        y = op("Add", x, linear(y, f + "4"))
        if i == 11 and axis == 1:
            y = norm(y, "final_norm")
        save("layer%02d" % (2 * i + axis), y, ["B", "T", 256], ["B", "T", 256])
for stem in [
    "mega",
    "bows",
    "synth",
    "digital-piano",
    "drums",
    "bass",
    "percussion",
    "keys",
    "woodwind",
    "brass",
    "vocal",
]:
    reset()
    W = load(stem)
    assert all(
        np.array_equal(w, W[k])
        for k, w in base.items()
        if not k.startswith("mask_estimators.")
    )
    out = []
    for j, sz in enumerate(bands):
        k = "mask_estimators.0.to_freqs.%d.0." % j
        z = op("Gather", "x", c(np.int64(j)), axis=1)
        y = op("Tanh", linear(z, k + "0", W))
        a, b = op("Split", linear(y, k + "2", W), c([sz, sz]), axis=1, N=2)
        out.append(op("Mul", a, op("Sigmoid", b)))
    save(stem, op("Concat", *out, axis=1), ["T", 62, 256], ["T", 4100])
    print(stem, flush=True)
