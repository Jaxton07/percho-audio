"""CPU experiment for the fixed, 3-step bilingual Matcha and 16 kHz Vocos graphs.
Export fresh directories only. Models stay separate from Percho's installed packs.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as oh
from onnx.numpy_helper import from_array, to_array

AM = "model-steps-3.onnx"
VOC = "vocos-16khz-univ.onnx"
HASHES = {
    AM: "524286bf6cf11be74329ae1c682ac69e34d6860c2ea9fd1290319d561540b16a",
    VOC: "b599142a1fb8ff03de3e84ac35ff537c619e56f4267a6fe894851a42844acf9e",
}
AUX = ["tokens.txt", "lexicon.txt", "number-zh.fst", "date-zh.fst", "phone-zh.fst"]
BLOCK = 32


def set_seed(model, seed):
    if seed is not None:
        for n in model.graph.node:
            if n.op_type == "RandomNormalLike":
                n.attribute.append(oh.make_attribute("seed", float(seed)))


def simplify(graph):
    # The 3 decoder steps reuse weights via different Identity aliases.
    aliases = {}
    stay = []
    for n in graph.node:
        for j, name in enumerate(n.input):
            n.input[j] = aliases.get(name, name)
        if n.op_type == "Identity":
            aliases[n.output[0]] = n.input[0]
        else:
            stay.append(n)
    del graph.node[:]
    graph.node.extend(stay)


def prune(graph):
    needed = {x.name for x in graph.output}
    stay = []
    for n in reversed(graph.node):
        if needed.intersection(n.output):
            needed.update(n.input)
            stay.append(n)
    weights = [w for w in graph.initializer if w.name in needed]
    del graph.node[:]
    graph.node.extend(reversed(stay))
    del graph.initializer[:]
    graph.initializer.extend(weights)


def eligible(n, weights):
    if n.op_type not in ("MatMul", "Conv") or n.input[1] not in weights:
        return False
    shape = weights[n.input[1]].dims
    if n.op_type == "MatMul":
        return len(shape) == 2 and shape[0] % BLOCK == 0
    return shape[0] > 1 and shape[1] % BLOCK == 0


def stride(n):
    return next(a.ints[0] for a in n.attribute if a.name == "strides")


def windows(x, kernel, step):
    # Match the [time offset, channel] ordering in the exported graph.
    x = np.pad(x.transpose(0, 2, 1), ((0, 0), (kernel // 2, kernel // 2), (0, 0)))
    length = x.shape[1] - kernel + 1
    return np.concatenate([x[:, i : i + length : step] for i in range(kernel)], axis=-1)


def collect(model, examples):
    """Collect input moments on separate prompts, and check the timestep constants."""
    g = model.graph
    weights = {i.name: i for i in g.initializer}
    targets = [n for n in g.node if eligible(n, weights)]
    fixed = [n.output[0] for n in g.node if n.op_type == "Gemm" and "/mlp/" in n.name]
    names = sorted(set(fixed + [n.input[0] for n in targets]))
    original_count = len(g.output)
    g.output.extend(oh.make_tensor_value_info(name, 1, None) for name in names)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    session = ort.InferenceSession(
        model.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    del g.output[original_count:]
    constants, moments, outputs = {}, {}, []
    for feeds in examples:
        tensors = session.run(None, feeds)
        outputs.append(tensors[0])
        values = dict(zip(names, tensors[original_count:], strict=True))
        for key in fixed:
            baseline = constants.setdefault(key, values[key])
            if not np.array_equal(values[key], baseline) or baseline.shape != (1, 256):
                raise ValueError("Time embedding is not constant for this export")
        for n in targets:
            key = n.input[1]
            x = values[n.input[0]]
            if n.op_type == "Conv":
                x = windows(x, weights[key].dims[-1], stride(n))
            x = x.reshape(-1, x.shape[-1])
            # Bound memory and calibration cost for long utterances.
            if len(x) > 96:
                x = x[np.linspace(0, len(x) - 1, 96).astype(int)]
            if key not in moments:
                moments[key] = [0, 0, 0]
            row = moments[key]
            row[0] += len(x)
            row[1] += x.sum(0)
            row[2] += x.T @ x
    return outputs, constants, moments


def fold_steps(g, constants):
    if len(constants) != 18:
        raise ValueError("Expected 3 steps with 6 time projections each")
    stay = [n for n in g.node if n.output[0] not in constants]
    del g.node[:]
    g.node.extend(stay)
    g.initializer.extend(from_array(value, key) for key, value in constants.items())
    prune(g)


def quantize(w, stats, bits=4):
    """Round to signed 4 or 8 bits. Optionally compensate for correlated inputs."""
    limit = (1 << (bits - 1)) - 1
    n, k = w.shape
    weights = w.reshape(n, -1, BLOCK)
    scale = np.maximum(np.abs(weights).max(axis=2) / limit, 1e-10)
    if stats is None:
        q = np.clip(np.rint(weights / scale[:, :, None]), -limit, limit)
        return q, scale, np.zeros(n, np.float32)
    count, sums, gram = stats
    mean = sums / count
    cov = gram / count - np.outer(mean, mean)
    cov = cov.astype(np.float64)
    # A ridge term limits corrections for poorly sampled directions.
    cov.flat[:: k + 1] += max(0.04 * np.trace(cov) / k, 1e-8)
    diag = cov.diagonal().astype(np.float32).reshape(1, -1, BLOCK)
    # Choose clipping per group, with closed-form weighted scale updates.
    best = np.full_like(scale, np.inf)
    initial = scale.copy()
    ratios = (1.0, 0.997, 0.994) if bits == 8 else (1.0, 0.93, 0.86, 0.79, 0.72)
    for ratio in ratios:
        s = initial[:, :, None] * ratio
        q = np.clip(np.rint(weights / s), -limit - 1, limit)
        s = (q * weights * diag).sum(2) / np.maximum((q * q * diag).sum(2), 1e-18)
        s = np.maximum(s, 1e-10)
        err = ((weights - q * s[:, :, None]) ** 2 * diag).sum(2)
        scale = np.where(err < best, s, scale)
        best = np.minimum(best, err)
    # Blocked GPTQ error feedback using the measured second moments.
    factor = np.linalg.cholesky(np.linalg.inv(cov)).T.astype(np.float32)
    buf = w.copy()
    codes = np.empty_like(buf)
    for start in range(0, k, BLOCK):
        end = start + BLOCK
        block = buf[:, start:end].copy()
        errors = np.empty_like(block)
        s = scale[:, start // BLOCK]
        for j in range(BLOCK):
            i = start + j
            codes[:, i] = np.clip(np.rint(block[:, j] / s), -limit - 1, limit)
            error = (block[:, j] - codes[:, i] * s) / factor[i, i]
            block[:, j:] -= error[:, None] * factor[i, i:end]
            errors[:, j] = error
        buf[:, end:] -= errors @ factor[start:end, end:]
    q = codes.reshape(weights.shape)
    bias = (w - (q * scale[:, :, None]).reshape(n, k)) @ mean
    return q, scale, bias


def compress(model, moments, mode):
    g = model.graph
    weights = {i.name: i for i in g.initializer}
    packed = {}
    nodes = []

    def const(name, value):
        g.initializer.append(from_array(np.asarray(value), name))
        return name

    for index, n in enumerate(g.node):
        if not eligible(n, weights):
            nodes.append(n)
            continue
        key = n.input[1]
        prefix = f"tiny{index}_"
        conv = n.op_type == "Conv"
        section = n.name.split("/")[1]
        bits = (
            8
            if section in ("encoder", "decoder")
            and mode in (section, "acoustic", "calibrated8")
            else 4
        )
        if key not in packed:
            w = to_array(weights[key])
            w = w.transpose(0, 2, 1).reshape(w.shape[0], -1) if conv else w.T
            stats = moments.get(key) if bits == 4 or mode == "calibrated8" else None
            q, scale, bias = quantize(np.ascontiguousarray(w), stats, bits)
            if bits == 8:
                data = (q + 128).astype(np.uint8)
            else:
                codes = (q + 8).astype(np.uint8)
                data = codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)
            packed[key] = (
                const(prefix + "codes", data),
                const(prefix + "scale", scale.ravel()),
                const(prefix + "bias", bias),
                w.shape,
            )
        code, scales, correction, (cols, k) = packed[key]

        def op(kind, args, suffix, output=None, **attrs):
            name = prefix + suffix
            y = output or name
            nodes.append(oh.make_node(kind, args, [y], name=name, **attrs))
            return y

        x = n.input[0]
        if conv:
            kernel = weights[key].dims[-1]
            step = stride(n)
            x = op("Transpose", [x], "to_time", perm=[0, 2, 1])
            if kernel > 1:
                p = kernel // 2
                padded = op(
                    "Pad", [x, const(prefix + "pads", [0, p, 0, 0, p, 0])], "pad"
                )
                slices = []
                for t in range(kernel):
                    end = t + 1 - kernel or 2**63 - 1
                    args = [
                        const(prefix + f"slice{t}_{j}", [val])
                        for j, val in enumerate((t, end, 1, step))
                    ]
                    slices.append(op("Slice", [padded, *args], f"slice{t}"))
                x = op("Concat", slices, "windows", axis=2)
        y = op(
            "MatMulNBits",
            [x, code, scales],
            "mul",
            domain="com.microsoft",
            N=cols,
            K=k,
            bits=bits,
            block_size=BLOCK,
        )
        y = op("Add", [y, correction], "adjust", None if conv else n.output[0])
        if conv:
            if len(n.input) > 2:
                y = op("Add", [y, n.input[2]], "bias_out")
            op("Transpose", [y], "back", n.output[0], perm=[0, 2, 1])
    del g.node[:]
    g.node.extend(nodes)
    prune(g)
    model.opset_import.append(oh.make_opsetid("com.microsoft", 1))
    print("Packed", len(packed), "unique matrices", flush=True)


def samples(log):
    content = log.read_text()
    if "OOV word skipped" in content:
        raise ValueError("Incomplete calibration lexicon")
    ids = re.findall(r"final IDs .*?: (\[.*?\])", content)
    if len(ids) < 12:
        raise ValueError("Expected native calibration tokens")
    for line in ids:
        x = np.array([json.loads(line)], np.int64)
        yield dict(
            x=x,
            x_length=np.array([x.shape[1]], np.int64),
            length_scale=np.array([1 / 0.95], np.float32),
            noise_scale=np.array([0.667], np.float32),
        )


def export(src, dest, log, modes, seed):
    for file, digest in HASHES.items():
        if hashlib.sha256((src / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected upstream model: " + file)
    for mode in modes:
        folder = dest / mode
        folder.mkdir(parents=True)
        for file in AUX:
            copyfile(src / file, folder / file)
    examples = list(samples(log))
    for file in (AM, VOC):
        m = onnx.load(src / file)
        simplify(m.graph)
        set_seed(m, 123)
        outputs, fixed, moments = collect(m, examples)
        if file == AM:
            examples = [{"mels": x} for x in outputs]
        del m
        for mode in modes:
            model = onnx.load(src / file)
            set_seed(model, seed)
            if mode != "ref":
                simplify(model.graph)
                if file == AM:
                    fold_steps(model.graph, fixed)
                if mode != "fold":
                    compress(
                        model,
                        {} if mode == "raw" else moments,
                        mode if file == AM else "voc",
                    )
            onnx.checker.check_model(model)
            out = dest / mode / file
            onnx.save(model, out)
            print(mode, file, out.stat().st_size, flush=True)
            del model
        del moments


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("calibration_log", type=Path)
    p.add_argument("--seed", type=float)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "ref",
            "fold",
            "raw",
            "fit",
            "encoder",
            "decoder",
            "acoustic",
            "calibrated8",
        ),
        default=["ref", "fold", "raw", "fit"],
    )
    a = p.parse_args()
    export(a.source, a.destination, a.calibration_log, a.modes, a.seed)
