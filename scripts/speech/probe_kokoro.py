# Extract the 73 projection outputs before nonlinearities; check actual ORT, not only matrix arithmetic.
from pathlib import Path
import argparse
import numpy as np
import onnxruntime as ort
import onnx


def submodel(src, outs):
    m = onnx.load(src / "model.int8.onnx")
    g = m.graph
    if not outs:
        users = {x: n for n in g.node for x in n.input}
        outs = []
        for n in g.node:
            if n.op_type == "MatMulInteger" and n.input[0].startswith("/Slice"):
                for _ in range(3):
                    n = users[n.output[0]]
                assert n.op_type == "Add"
                outs.append(n.output[0])
        assert len(outs) == 73
    nodes = []
    w = set(outs)
    for n in reversed(g.node):
        if any(o in w for o in n.output):
            nodes.append(n)
            w.update(n.input)
    init = [t for t in g.initializer if t.name in w]
    sm = onnx.helper.make_graph(
        list(reversed(nodes)),
        "style",
        [v for v in g.input if v.name in w],
        [
            onnx.helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, [1, None])
            for k in outs
        ],
        initializer=init,
    )
    m.graph.CopyFrom(sm)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        m.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    ), outs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure the 73 style projections, including biases, with ONNX Runtime."
    )
    for name in ("source", "reference", "raw", "fitted"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ids", nargs="+", type=int, default=[19, 0, 58])
    args = parser.parse_args()
    a, outs = submodel(args.reference, None)
    b, _ = submodel(args.raw, outs)
    c, _ = submodel(args.fitted, outs)
    bank = np.fromfile(args.source / "voices.bin", np.float32).reshape(103, 510, 256)
    for speaker in args.ids:
        rows = bank[speaker]
        fit = np.arange(len(rows)) % 5 != 0
        seen = {row.tobytes() for row in rows[fit]}
        valid = np.unique(
            [row for row in rows[~fit] if row.tobytes() not in seen], axis=0
        )
        norms = np.zeros(3)
        for row in valid:
            x, y, z = [
                np.concatenate(obj.run(None, {"style": row[None, :]}), axis=1).astype(
                    np.float64
                )
                for obj in [a, b, c]
            ]
            norms += [np.sum(x * x), np.sum((x - y) ** 2), np.sum((x - z) ** 2)]
        print(
            "Voice",
            speaker,
            "unique lengths",
            len(valid),
            "relative RMS (raw,corrected) incl bias",
            np.sqrt(norms[1:] / norms[0]),
            flush=True,
        )
