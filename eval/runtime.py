"""Alternate the Rust and Node workers on the same seeded inputs. Requires the Kokoro/Matcha comparison runner."""

from pathlib import Path
import argparse
import subprocess
import json
import time

parser = argparse.ArgumentParser(description=__doc__)
for name in ("cli", "node_runner", "native", "indexed", "out"):
    parser.add_argument(name, type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True)
texts = [
    line
    for line in Path(__file__).with_name("prefix.txt").read_text().splitlines()
    if line and not line.startswith("[")
][:12]
results = {}
for i in range(3):
    for front, pack in (("native", args.native), ("lean", args.indexed)):
        tag = f"{front}{i}"
        for program in (
            ("node", "rust") if (i + (front == "lean")) % 2 == 0 else ("rust", "node")
        ):
            dest = args.out / (tag + program)
            start = time.perf_counter()
            if program == "rust":
                run = subprocess.run(
                    [args.cli.resolve(), "render", pack, dest],
                    input="\n".join(texts) + "\n",
                    text=True,
                    stdout=subprocess.PIPE,
                    check=True,
                )
                row = json.loads(run.stdout)
            else:
                subprocess.run(
                    ["node", args.node_runner, pack, dest, "paired"], check=True
                )
                row = json.loads((dest / "results.json").read_text())
                row["first"] = row.pop("cold")
                if [part["text"] for part in row.pop("parts")] != texts:
                    raise ValueError("Benchmark inputs differ")
            row["wall"] = round(1000 * (time.perf_counter() - start))
            results.setdefault(f"{front}-{program}", []).append(row)
        for j in range(len(texts)):
            a, b = (args.out / (tag + name) / f"{j}.wav" for name in ("rust", "node"))
            if a.read_bytes() != b.read_bytes():
                raise ValueError(f"Non-identical outputs {a} and {b}")
(args.out / "runtime.json").write_text(json.dumps(results, indent=2))
