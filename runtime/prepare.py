"""Build four FP16-storage ONNX networks from the pinned SynthSOD release."""

import argparse
import codecs
import collections
import hashlib
import io
import os
import pickle
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

URL = "https://github.com/repertorium/SynthSOD-Baseline/releases/download/pretrained-models/SynthSOD-Baseline-pretrained-models.zip"
SHA = "52ce6c91a6222df07878bb369b1518c0aaf98379e3a5219434fd4d1c8623ed1e"
GROUPS = ["strings", "woodwinds", "brass", "percussion"]


def read_state(data):
    # Read only plain tensors from this exact, digest-verified release.
    z = zipfile.ZipFile(io.BytesIO(data))
    p = next(n[:-8] for n in z.namelist() if n.endswith("data.pkl"))

    def tensor(store, offset, shape, strides, *args):
        assert offset == 0
        a = store.reshape(shape)
        assert all(i == j * a.itemsize for i, j in zip(a.strides, strides))
        return a

    class Reader(pickle.Unpickler):
        def find_class(self, m, k):
            return {
                ("collections", "OrderedDict"): collections.OrderedDict,
                ("torch._utils", "_rebuild_tensor_v2"): tensor,
                ("torch", "FloatStorage"): "<f4",
                ("torch", "LongStorage"): "<i8",
                ("torch.torch_version", "TorchVersion"): str,
                ("numpy.core.multiarray", "scalar"): lambda *args: 1487,
                ("numpy", "dtype"): np.dtype,
                ("_codecs", "encode"): codecs.encode,
            }[m, k]

        def persistent_load(self, idx):
            _, dtype, key, _, n = idx
            return np.frombuffer(z.read(p + "data/" + key), dtype, count=n)

    return Reader(io.BytesIO(z.read(p + "data.pkl"))).load()


def convert(data, out):
    model = read_state(data)
    keys = model["model_args"]["sources"]
    w = model["state_dict"]
    ops = []
    consts = []

    def node(op, *args, **kw):
        name = "v" + str(len(ops))
        ops.append(h.make_node(op, list(args), [name], **kw))
        return name

    def c(a):
        a = np.asarray(a)
        name = "w" + str(len(consts))
        half = a.size > 100000 and a.dtype == np.float32
        consts.append(nh.from_array(a.astype("float16") if half else a, name))
        return node("Cast", name, to=T.FLOAT) if half else name

    def layer(x, key, i):
        y = node("MatMul", x, c(w[key + str(i) + ".weight"].T))
        bn = lambda s: w[key + str(i + 1) + "." + s]
        scale = bn("weight") / np.sqrt(bn("running_var") + 1e-5)
        return node(
            "Add", node("Mul", y, c(scale)), c(bn("bias") - bn("running_mean") * scale)
        )

    enc = []
    for k in keys:
        x = node("Add", "magnitude", c(w["mean_scale.input_mean_" + k]))
        x = node("Mul", x, c(w["mean_scale.input_scale_" + k]))
        enc.append(node("Tanh", layer(x, "layer_enc." + k + ".enc.", 0)))
    bridge = node("Mean", *enc)
    hidden = []
    for k in keys:
        x = node("Reshape", bridge, c([-1, 1, 512]))
        for j in range(3):

            def pair(kind):
                # PyTorch IFGO -> ONNX IOFC.
                def direction(suffix):
                    a = w["layer_lstm." + k + "." + kind + "_l" + str(j) + suffix]
                    return np.concatenate([np.split(a, 4)[i] for i in [0, 3, 1, 2]])

                return np.stack([direction(""), direction("_reverse")])

            b = np.concatenate([pair("bias_ih"), pair("bias_hh")], axis=1)
            y = node(
                "LSTM",
                x,
                c(pair("weight_ih")),
                c(pair("weight_hh")),
                c(b),
                direction="bidirectional",
                hidden_size=256,
            )
            x = node("Reshape", y, c([-1, 1, 512]))
        hidden.append(node("Reshape", x, c([-1, 512])))
    merged = node("Concat", bridge, node("Mean", *hidden), axis=1)
    outs = []
    for k in keys:
        prefix = "layer_dec." + k + ".dec."
        y = layer(node("Relu", layer(merged, prefix, 0)), prefix, 3)
        y = node(
            "Add",
            node("Mul", y, c(w["mean_scale.output_scale_" + k])),
            c(w["mean_scale.output_mean_" + k]),
        )
        ops.append(h.make_node("Relu", [y], [k]))
        outs.append(h.make_tensor_value_info(k, T.FLOAT, ["frames", 2049]))
    g = h.make_graph(
        ops,
        "SynthSOD-XUMX",
        [h.make_tensor_value_info("magnitude", T.FLOAT, ["frames", 1487])],
        outs,
        consts,
    )
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(m)
    tmp = out.with_suffix(".tmp")
    onnx.save(m, tmp)
    tmp.replace(out)
    print(out, keys, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("destination", type=Path)
    ap.add_argument("--archive", type=Path)
    a = ap.parse_args()
    d = a.destination
    d.mkdir(exist_ok=True, parents=True)
    f = a.archive or d / "synthsod.zip"
    if not f.exists() and not a.archive:
        print("Downloading SynthSOD (770 MB)", flush=True)
        urllib.request.urlretrieve(URL, str(f) + ".part")
        os.replace(str(f) + ".part", f)
    with f.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected archive SHA256. Check the official release.")
    with zipfile.ZipFile(f) as z:
        for name in GROUPS:
            convert(
                z.read("exp/train_xumx_synthsod_" + name + "/best_model.pth"),
                d / (name + ".onnx"),
            )
