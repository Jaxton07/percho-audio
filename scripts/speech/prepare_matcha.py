"""Prepare the calibrated Matcha pack for low-memory local CPU experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import onnx
import onnxruntime as ort


def shorten_names(graph):
    # Keep the public interface and metadata. Internal debug names are large
    # and repeated in thousands of graph edges at session initialization.
    names = {value.name: value.name for value in [*graph.input, *graph.output]}

    def compact(name):
        if not name:
            return name
        return names.setdefault(name, f"t{len(names)}")

    del graph.value_info[:]
    for tensor in graph.initializer:
        tensor.name = compact(tensor.name)
    for node in graph.node:
        node.name = ""
        for edges in (node.input, node.output):
            for i, name in enumerate(edges):
                edges[i] = compact(name)


def prepare(source, destination, seed=None):
    if destination.exists():
        raise FileExistsError(destination)
    manifest = Path(__file__).resolve().parents[2] / "models/matcha-calibrated8.json"
    files = json.loads(manifest.read_text())
    for name, expected in files.items():
        with (source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source file {name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        pack = Path(tmp) / "pack"
        pack.mkdir()
        for name in files:
            if not name.endswith(".onnx"):
                shutil.copyfile(source / name, pack / name)
                continue
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            options.optimized_model_filepath = str(Path(tmp) / name)
            ort.InferenceSession(str(source / name), options, providers=["CPUExecutionProvider"])
            model = onnx.load(options.optimized_model_filepath)
            if seed is not None and name == "model-steps-3.onnx":
                noise, = (n for n in model.graph.node if n.op_type == "RandomNormalLike")
                noise.attribute.append(onnx.helper.make_attribute("seed", float(seed)))
            shorten_names(model.graph)
            onnx.save_model(
                model, pack / name, save_as_external_data=True,
                all_tensors_to_one_file=True, location=Path(name).stem + ".data",
                size_threshold=16384,
            )
            # The optimized graph includes ORT-specific operators.
            ort.InferenceSession(str(pack / name), providers=["CPUExecutionProvider"])
        for name in ("NOTICE.md", "Apache-2.0.txt"):
            if (source / name).is_file():
                shutil.copyfile(source / name, pack / name)
        pack.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, help="For repeatable listening tests only")
    args = parser.parse_args()
    prepare(args.source, args.destination, args.seed)
