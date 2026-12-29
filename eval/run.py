"""Replay paired Matcha evaluation using local assets only, in a new directory."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from factorial import prepare

E = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "mixed", "sense", "xasr", "runner", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calibrated", type=Path)
    args = parser.parse_args()
    out = args.destination
    out.mkdir(parents=True)
    packs = out / "packs"
    prepare(args.original, args.mixed, packs, 123)
    modes = {name: packs / name for name in ("fp", "mix", "am", "voc")}
    if args.calibrated:
        prepare(args.original, args.calibrated, out / "second", 123)
        modes["calibrated8"] = out / "second" / "mix"
    focus = (E / "corpus.txt").read_text().splitlines()[1]
    repeats = out / "probe.txt"
    repeats.write_text(
        (E / "prefix.txt").read_text().rstrip()
        + "\n[repeat.anchor]\n"
        + (focus + "\n") * 40
    )
    for group, corpus in (("samples", E / "corpus.txt"), ("reps", repeats)):
        for mode, pack in modes.items():
            directory = out / group / mode
            subprocess.run(
                ["node", E / "render.mjs", pack, directory, corpus],
                check=True,
                env=dict(os.environ, MATCHA_NOISE="0.667"),
            )
            manifest = directory / "score.json"
            for file, cmd in (
                ("transcripts", ["node", args.runner, manifest, args.xasr, "--app"]),
                ("sense", ["node", E / "sense.mjs", args.sense, manifest]),
            ):
                with (directory / (file + ".jsonl")).open("x") as handle:
                    subprocess.run(cmd, check=True, stdout=handle)
    report = out / "report"
    extra = ["--extra", "calibrated8"] if args.calibrated else []
    subprocess.run([sys.executable, E / "score.py", out, report, *extra], check=True)
    subprocess.run([sys.executable, E / "listen.py", out, report], check=True)


if __name__ == "__main__":
    main()
