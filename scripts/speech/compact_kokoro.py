"""Experimental, standalone Kokoro v1.1-zh export. Never edit the installed pack."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfile

import onnx

MODEL = "model.int8.onnx"
FILES = [
    "tokens.txt",
    "lexicon-us-en.txt",
    "lexicon-zh.txt",
    "date-zh.fst",
    "phone-zh.fst",
    "number-zh.fst",
    "LICENSE",
    "README.md",
]


def select(model, bank, ids):
    meta = {p.key: p.value for p in model.metadata_props}
    names = meta["speaker_names"].split(",")
    steps, one, width = map(int, meta["style_dim"].split(","))
    stride = steps * width * 4
    if (
        one != 1
        or int(meta["n_speakers"]) != len(names)
        or len(bank) != len(names) * stride
        or meta["model_type"] != "kokoro"
    ):
        raise ValueError("Unexpected voice bank layout")
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(i < 0 or i >= len(names) for i in ids)
    ):
        raise ValueError("Invalid voice IDs")
    kept = [names[i] for i in ids]
    meta.update(
        n_speakers=str(len(ids)),
        speaker_names=",".join(kept),
        id2speaker=",".join(f"{i}->{name}" for i, name in enumerate(kept)),
        speaker2id=",".join(f"{name}->{i}" for i, name in enumerate(kept)),
    )
    onnx.helper.set_model_props(model, meta)
    return b"".join(bank[i * stride : (i + 1) * stride] for i in ids)


def order_nodes(graph):
    # The original export puts Loop before the two SplitToSequence values
    # captured by its body. ORT resolves them, the ONNX checker requires order.
    owners = {out for node in graph.node for out in node.output if out}
    pending = []
    for node in graph.node:
        deps = set(node.input)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                deps.update(i for n in attr.g.node for i in n.input if i in owners)
        pending.append((node, deps & owners))
    done, result = set(), []
    while pending:
        old = pending
        pending = []
        for node, deps in old:
            if deps <= done:
                done.update(node.output)
                result.append(node)
            else:
                pending.append((node, deps))
        if len(pending) == len(old):
            raise ValueError("Unexpected cyclic dependencies")
    del graph.node[:]
    graph.node.extend(result)


def compress(graph, mode):
    # In this export the first ALBERT pass uses uint8 matrices, while
    # eleven more passes reference float copies of the same six matrices.
    weights = {x.name: x for x in graph.initializer}
    names = {
        n
        for n, w in weights.items()
        if n.startswith("onnx::MatMul_")
        and w.data_type == onnx.TensorProto.FLOAT
        and len(w.dims) == 2
        and n + "_quantized" in weights
    }
    aliases = {
        n.output[0]: n.input[0]
        for n in graph.node
        if n.op_type == "Identity" and n.input[0] in names
    }
    if len(names) != 6 or len(aliases) != 66:
        raise ValueError("Unexpected shared encoder structure")
    nodes = []
    for name in sorted(names):
        w = weights[name]
        if mode == "reuse8":
            nodes.append(
                onnx.helper.make_node(
                    "DequantizeLinear",
                    [
                        name + suffix
                        for suffix in ("_quantized", "_scale", "_zero_point")
                    ],
                    [name],
                    name="reuse_" + name,
                )
            )
        elif mode == "q4":
            import numpy as np
            from onnxruntime.capi._pybind_state import quantize_matmul_4bits

            rows, cols = w.dims
            block = 32
            groups = rows // block
            packed = np.zeros((cols, groups, block // 2), dtype=np.uint8)
            scales = np.zeros(cols * groups, dtype=np.float32)
            zeros = np.zeros(cols * ((groups + 1) // 2), dtype=np.uint8)
            quantize_matmul_4bits(
                packed,
                onnx.numpy_helper.to_array(w),
                scales,
                zeros,
                block,
                cols,
                rows,
                True,
            )
            graph.initializer.extend(
                [
                    onnx.numpy_helper.from_array(packed, name + "_packed"),
                    onnx.numpy_helper.from_array(scales, name + "_scales4"),
                ]
            )
    for n in graph.node:
        if n.op_type == "Identity" and n.output[0] in aliases:
            continue
        if n.op_type == "MatMul" and n.input[1] in aliases:
            name = aliases[n.input[1]]
            if mode == "q4":
                k, columns = weights[name].dims
                n = onnx.helper.make_node(
                    "MatMulNBits",
                    [n.input[0], name + "_packed", name + "_scales4"],
                    list(n.output),
                    name=n.name,
                    domain="com.microsoft",
                    K=k,
                    N=columns,
                    bits=4,
                    block_size=32,
                )
            else:
                n.input[1] = name
        nodes.append(n)
    del graph.node[:]
    graph.node.extend(nodes)
    keep = [w for w in graph.initializer if w.name not in names]
    del graph.initializer[:]
    graph.initializer.extend(keep)


def specialize(graph, bank, calibrated):
    """Quantize only the 73 linear maps of the two speaker-vector halves."""
    from collections import defaultdict
    import numpy as np
    from onnx.numpy_helper import from_array, to_array

    styles = np.frombuffer(bank, np.float32).reshape(-1, 510, 256)
    weights = {t.name: t for t in graph.initializer}
    users = defaultdict(list)
    for n in graph.node:
        for x in n.input:
            users[x].append(n)
    remove, extra, unused = set(), [], set()
    # Split by length, never by test waveform. Approximate the input rounding
    # of the shipped DynamicQuantizeLinear on each 128-dimensional slice.
    score = np.zeros(3)
    for name, start in [("/Slice_output_0", 128), ("/Slice_2_output_0", 0)]:
        data = styles[:, :, start : start + 128].reshape(-1, 128)
        lo = np.minimum(data.min(axis=1, keepdims=True), 0)
        hi = np.maximum(data.max(axis=1, keepdims=True), 0)
        step = (hi - lo) / 255
        step[step == 0] = 1
        zero = np.rint(-lo / step)
        ref = (np.clip(np.rint(data / step) + zero, 0, 255) - zero) * step
        fit = np.arange(len(data)) % 5 != 0
        # Reuse activation quantization for the new projection, for a fair control.
        x = ref.astype(np.float64)
        mean = x[fit].mean(axis=0)
        centered = x[fit] - mean
        cov = centered.T @ centered / fit.sum()
        # Long lengths sometimes repeat a style. Exclude any row seen during
        # calibration and score each distinct remaining reference just once.
        seen = {row.tobytes() for row in x[fit]}
        valid = np.unique([row for row in x[~fit] if row.tobytes() not in seen], axis=0)
        if not len(valid):
            raise ValueError("Need validation styles not used by the correction")
        print("Distinct unseen rows for", name, len(valid))
        val_cov = valid.T @ valid / len(valid)
        extra.append(
            onnx.helper.make_node(
                "DequantizeLinear",
                [name + "_quantized", name + "_scale", name + "_zero_point"],
                [name + "_dequant"],
                name=name + "_dequant",
            )
        )
        for mm in list(users[name + "_quantized"]):
            if mm.op_type != "MatMulInteger":
                raise ValueError("Unexpected style projection")
            key = mm.input[1].removesuffix("_quantized")
            w = (
                to_array(weights[mm.input[1]]).astype(np.float64)
                - to_array(weights[mm.input[3]])
            ) * to_array(weights[key + "_scale"])
            (cast,) = users[mm.output[0]]
            (mul,) = users[cast.output[0]]
            (add,) = users[mul.output[0]]
            if [cast.op_type, mul.op_type, add.op_type] != ["Cast", "Mul", "Add"]:
                raise ValueError("Unexpected projection output")
            bias = weights[add.input[1]]
            if len(users[bias.name]) != 1:
                raise ValueError("Shared bias")
            # Four signed 4-bit blocks per output channel, each of width 32.
            blocks = w.T.reshape(-1, 4, 32)
            scale = np.maximum(np.max(np.abs(blocks), axis=2) / 7, 1e-12)
            q = np.clip(np.rint(blocks / scale[:, :, None]), -7, 7)
            residual = w - (q * scale[:, :, None]).reshape(-1, 128).T
            score[0] += (w * (val_cov @ w)).sum()
            score[1] += (residual * (val_cov @ residual)).sum()
            correction = np.zeros(w.shape[1])
            if calibrated:
                # Closed-form ridge correction per column. No optimizer,
                # training pairs, gradients, or changes to other layers.
                gram = np.einsum(
                    "nai,aibj,nbj->nab", q, cov.reshape(4, 32, 4, 32), q, optimize=True
                )
                rhs = np.einsum("nai,nai->na", q, (cov @ residual).T.reshape(-1, 4, 32))
                ridge = np.maximum(gram.trace(axis1=1, axis2=2) * 1e-5, 1e-10)
                delta = np.linalg.solve(
                    gram + np.eye(4) * ridge[:, None, None], rhs[:, :, None]
                )[:, :, 0]
                scale += np.clip(delta, -0.4 * scale, 0.4 * scale)
                residual = w - (q * scale[:, :, None]).reshape(-1, 128).T
                correction = mean @ residual
                bias.CopyFrom(
                    from_array(
                        (to_array(bias) + correction).astype(np.float32), bias.name
                    )
                )
            score[2] += (
                (residual * (val_cov @ residual)).sum()
                - 2 * (valid.mean(axis=0) @ residual) @ correction
                + correction @ correction
            )
            codes = (q + 8).astype(np.uint8)
            packed = codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
            graph.initializer.extend(
                [
                    from_array(packed, key + "_q4"),
                    from_array(scale.astype(np.float32).ravel(), key + "_s4"),
                ]
            )
            extra.append(
                onnx.helper.make_node(
                    "MatMulNBits",
                    [name + "_dequant", key + "_q4", key + "_s4"],
                    [mul.output[0]],
                    name=mm.name + "_q4",
                    domain="com.microsoft",
                    K=128,
                    N=w.shape[1],
                    bits=4,
                    block_size=32,
                )
            )
            remove.update([mm.name, cast.name, mul.name])
            unused.update([mm.input[1], mm.input[3]])
    if len(extra) != 75:
        raise ValueError("Expected 73 style projections")
    nodes = [n for n in graph.node if n.name not in remove]
    del graph.node[:]
    graph.node.extend(nodes + extra)
    kept = [w for w in graph.initializer if w.name not in unused]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    print(
        "Held-out length projection relative RMS (before / after)",
        np.sqrt(np.maximum(score[1:], 0) / score[0]),
    )


def export(source, dest, ids, mode, seed):
    path = source / MODEL
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "6fecfd4acbca77f759df4236dfd67b029942147cc04c033999e794d950cad467"
    ):
        raise ValueError("Expected sherpa-onnx kokoro-int8-multi-lang-v1_1")
    model = onnx.load(path)
    bank = (source / "voices.bin").read_bytes()
    if (
        hashlib.sha256(bank).hexdigest()
        != "e64a5a581d8c2a350d848f51c3121657cd83aa07ed6109172177345874a7244c"
    ):
        raise ValueError("Unexpected voice bank")
    if ids is not None:
        bank = select(model, bank, ids)
    if seed is not None:
        # Control the two excitation noise sources for waveform comparisons only.
        for i, node in enumerate(
            n for n in model.graph.node if n.op_type.startswith("Random")
        ):
            node.attribute.append(onnx.helper.make_attribute("seed", float(seed + i)))
    if mode.startswith("style"):
        specialize(model.graph, bank, mode == "style-fit")
    elif mode != "stock":
        compress(model.graph, mode)
    order_nodes(model.graph)
    onnx.checker.check_model(model)
    dest.mkdir(parents=True, exist_ok=False)
    onnx.save(model, dest / MODEL)
    (dest / "voices.bin").write_bytes(bank)
    for file in FILES:
        copyfile(source / file, dest / file)
    print(
        dest, "bytes", sum(x.stat().st_size for x in dest.iterdir()), "bank", len(bank)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--ids", type=int, nargs="+", help="Original speaker IDs, in new index order"
    )
    parser.add_argument(
        "--mode",
        choices=["stock", "reuse8", "q4", "style4", "style-fit"],
        default="stock",
    )
    parser.add_argument(
        "--seed", type=int, help="Fixed ONNX noise for paired tests only"
    )
    args = parser.parse_args()
    export(args.pack, args.output, args.ids, args.mode, args.seed)
