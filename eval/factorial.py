"""Make matched Matcha runs from one upstream pair and one candidate pair."""

from pathlib import Path
import argparse
from shutil import copyfile
import onnx

AM = "model-steps-3.onnx"
VOC = "vocos-16khz-univ.onnx"


def prepare(src, candidate, dest, seed):
    for tag, acoustic, vocoder in (
        ("fp", src, src),
        ("am", candidate, src),
        ("voc", src, candidate),
        ("mix", candidate, candidate),
    ):
        folder = dest / tag
        folder.mkdir(parents=True)
        for file in (
            "tokens.txt",
            "lexicon.txt",
            "date-zh.fst",
            "phone-zh.fst",
            "number-zh.fst",
        ):
            copyfile(candidate / file, folder / file)
        copyfile(vocoder / VOC, folder / VOC)
        model = onnx.load(acoustic / AM)
        random = [n for n in model.graph.node if n.op_type.startswith("Random")]
        if len(random) != 1 or any(a.name == "seed" for a in random[0].attribute):
            raise ValueError("Expected one unseeded noise generator")
        random[0].attribute.append(onnx.helper.make_attribute("seed", float(seed)))
        onnx.checker.check_model(model)
        onnx.save(model, folder / AM)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "candidate", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()
    prepare(args.source, args.candidate, args.destination, args.seed)
