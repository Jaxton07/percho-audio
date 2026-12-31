"""Export lossless or mixed-precision packs for the X-ASR 480 ms CPU worker."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

MANIFEST = Path(__file__).resolve().parents[2] / "models/x-asr-480.json"
ENCODER = "encoder.int8.onnx"


def verify(source):
    for name, digest in json.loads(MANIFEST.read_text()).items():
        with (source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"unexpected original X-ASR file: {name}")


def parameters(source):
    import onnx
    from onnx.numpy_helper import to_array

    model = onnx.load(source / ENCODER)
    meta = {p.key: p.value for p in model.metadata_props}
    cfg = dict(
        left_context=256,
        chunk=24,
        context=2,
        n_stacks=6,
        pos_dim=48,
        n_langs=1,
        shared=5000,
        lang_size=0,
    )
    for name, key in [
        ("num_encoder_layers", "num_encoder_layers"),
        ("encoder_dim", "encoder_dims"),
        ("num_heads", "num_heads"),
        ("query_head_dim", "query_head_dims"),
        ("cnn_module_kernel", "cnn_module_kernels"),
    ]:
        cfg.update({f"{name}.{i}": int(v) for i, v in enumerate(meta[key].split(","))})
    for i, left in enumerate(meta["left_context_len"].split(",")):
        cfg[f"downsampling_factor.{i}"] = cfg["left_context"] // int(left)
        cfg[f"pos_head_dim.{i}"] = 4

    graph = model.graph
    arrays = {t.name: to_array(t) for t in graph.initializer}
    weights = {k: (v, None) for k, v in arrays.items() if not k.startswith("onnx::")}
    # Recover exported linear names from their bias additions. Positional
    # projections have no bias and occur in encoder layer order.
    biases = {
        n.input[1]: n.input[0]
        for n in graph.node
        if n.op_type == "Add" and n.input[0].endswith(".bias")
    }
    positions = iter(
        [
            s.removesuffix("in_proj.bias") + "linear_pos.weight"
            for s in biases.values()
            if "self_attn_weights.in_proj.bias" in s
        ]
    )
    for n in graph.node:
        if n.op_type != "MatMulInteger":
            continue
        result = n.output[0].removesuffix("_output_quantized")
        key = (
            next(positions)
            if result.startswith("/linear_pos")
            else biases[result].removesuffix(".bias") + ".weight"
        )
        name = n.input[1]
        if arrays[n.input[3]].item() != 0 or key in weights:
            raise ValueError(key)
        weights[key] = (
            arrays[name].T,
            arrays[name.removesuffix("_quantized") + "_scale"],
        )

    # Each chunkwise convolution uses the left and right slices of one scale.
    slices = iter(
        arrays[n.input[0]]
        for n in graph.node
        if n.op_type == "Slice" and n.input[0] in arrays
    )
    for n in graph.node:
        if n.op_type == "Conv" and ".chunkwise_conv.weight" in n.input[1]:
            prefix = n.input[1].removesuffix(".weight")
            weights[prefix + "_scale"] = np.stack([next(slices), next(slices)]), None
    down = [
        arrays[n.input[1]]
        for n in graph.node
        if n.op_type == "Mul" and n.output[0].startswith("/downsample")
    ]
    if len(down) != 6 or sum(scale is not None for _, scale in weights.values()) != 344:
        raise ValueError("unexpected encoder layout")
    for i, x in enumerate(down, 1):
        key = (
            "encoder.downsample_output.bias"
            if i == 6
            else f"encoder.encoders.{i}.downsample.bias"
        )
        weights[key] = x, None  # already softmaxed in the export
    weights["lang_embed.weight"] = np.zeros((1, 192), np.float32), None
    for t in onnx.load(source / "decoder.onnx").graph.initializer:
        weights[t.name] = to_array(t), None
    join = {
        t.name: to_array(t)
        for t in onnx.load(source / "joiner.int8.onnx").graph.initializer
    }
    if join["output_linear.weight_zero_point"].item() != 0:
        raise ValueError("nonzero output zero point")
    weights["joiner.output_linear.weight"] = (
        join["output_linear.weight_quantized"].T,
        join["output_linear.weight_scale"],
    )
    weights["joiner.output_linear.bias"] = join["output_linear.bias"], None
    for part in ["encoder_proj", "decoder_proj"]:
        for suffix in [".weight", ".bias"]:
            weights["joiner." + part + suffix] = weights.pop(part + suffix)
    tokens = []
    for line in (source / "tokens.txt").read_text().splitlines():
        piece, index = line.rsplit(" ", 1)
        if int(index) != len(tokens):
            raise ValueError("token order")
        tokens.append(piece.replace("▁", " "))
    if len(tokens) != 5000 or tokens[0] != "<blk>" or tokens[4015] != "<unk>":
        raise ValueError("unexpected token layout")
    return cfg, weights, tokens


def embedding_i8(x):
    peak = np.max(np.abs(x), axis=1)
    scale = np.where(peak == 0, np.float32(1), peak / np.float32(127))
    return np.rint(x / scale[:, None]).astype(np.int8), scale


def grouped_i4(matrix, scale, group=64):
    """Fit signed 4-bit groups in original INT8 units, with FP16 scales."""
    x = np.ascontiguousarray(matrix).reshape(-1, group).astype(np.float32)
    # Give the larger extreme the extra level at -8, flipping the scale
    # when needed. Compare clipping thresholds after a least-squares refit.
    lo, hi = x.min(1), x.max(1)
    peak = np.where(hi > -lo, -hi, -lo)
    peak[peak == 0] = 1
    error = np.full(len(x), np.inf, np.float32)
    codes = np.empty(x.shape, np.int8)
    scales = np.empty(len(x), "<f2")
    for divisor in (7, 7.5, 8, 8.5, 9, 10):
        q = np.rint(x * (np.float32(divisor) / peak)[:, None]).clip(-8, 7)
        step = (q * x).sum(1) / np.maximum((q * q).sum(1), 1)
        stored = (step * scale).astype("<f2")
        delta = x - q * (stored.astype(np.float32) / scale)[:, None]
        loss = (delta * delta).sum(1)
        mask = loss < error
        error[mask] = loss[mask]
        codes[mask] = q[mask]
        scales[mask] = stored[mask]
    if not np.isfinite(error).all():
        raise ValueError("non-finite INT4 reconstruction error")
    nibbles = (codes + 8).astype(np.uint8)
    return nibbles[:, ::2] | (nibbles[:, 1::2] << 4), scales


def use_i4(name, width):
    return (
        name.startswith("encoder.encoders.")
        and name.split(".")[2] in ("1", "2", "3", "4")
        and width % 64 == 0
    )


def write_pack(f, cfg, weights, tokens, *, mixed=False):
    """Use the vendored tensor container, with an X-ASR-specific signature."""

    def put(fmt, *values):
        f.write(struct.pack("<" + fmt, *values))

    def string(s):
        b = s.encode()
        put("H", len(b))
        f.write(b)

    def align():
        f.write(bytes(-f.tell() % 4))

    f.write(b"PXA2" if mixed else b"PXA1")
    put("I", len(cfg))
    for k, v in cfg.items():
        string(k)
        put("i", v)
    put("I", 1)
    string("lang.0")
    string("zh-en")
    put("I", len(weights))
    for k, (x, scale) in sorted(weights.items()):
        if mixed and k == "decoder.embedding.weight":
            x, scale = embedding_i8(x)
        string(k)
        put("BB", scale is not None, x.ndim)
        put("I" * x.ndim, *x.shape)
        if scale is None:
            if x.dtype != np.float32:
                raise ValueError(k)
            align()
            f.write(x.astype("<f4", copy=False).tobytes())
        else:
            if x.dtype != np.int8 or x.ndim != 2 or x.shape[1] % 16 != 0:
                raise ValueError(k)
            if mixed and use_i4(k, x.shape[1]):
                raw, scales = grouped_i4(x, scale)
                put("BIB", 4, 64, 1)
            else:
                raw = x
                scales = np.broadcast_to(scale, (x.shape[0],)).astype("<f4")
                put("BIB", 8, x.shape[1], 0)
            align()
            f.write(raw.tobytes())
            align()
            f.write(scales.tobytes())
    put("I", len(tokens))
    for t in tokens:
        string(t)


def prepare(source, destination, *, mixed=False):
    if destination.exists():
        raise FileExistsError(destination)
    verify(source)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "xasr.pxa"
        with path.open("xb") as f:
            write_pack(f, *parameters(source), mixed=mixed)
        with path.open("rb") as f:
            print(path.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest())
        destination.mkdir()
        path.rename(destination / path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--mixed",
        action="store_true",
        help="use INT4 in the middle encoder stacks and INT8 embeddings",
    )
    a = p.parse_args()
    prepare(a.source, a.destination, mixed=a.mixed)
