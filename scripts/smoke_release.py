"""Verify a platform's archives and exercise both workers before publication."""

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from release import DIST, ROOT, TARGET, digest


# Immutable release containing the original Linxi worker on all five targets.
LINXI_INDEX = "7071636a186c4532c579e295a2f527654b249abe74d2372ba2306c9d65a5df65"


def unpack(directory, root, name, info):
    archive = directory / (name + ".tar.gz")
    if archive.stat().st_size != info["bytes"] or digest(archive) != info["digest"]:
        raise ValueError(name)
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    files = {p.name: digest(p) for p in (root / name).iterdir()}
    if files != info["files"]:
        raise ValueError(f"invalid {name} files")


def compare_linxi(directory, root, full, voice):
    index = directory / "index.json"
    if digest(index) != LINXI_INDEX:
        raise ValueError("unexpected v0.3.0 reference index")
    assets = json.loads(index.read_text())["assets"]
    if {p.name: digest(p) for p in voice.iterdir()} != assets["mili-linxi"]["files"]:
        raise ValueError("Linxi pack changed since v0.3.0")
    name = "runtime-" + TARGET
    unpack(directory, root, name, assets[name])
    reference = root / name / full.name
    for rate in (24000, 16000):
        before = root / f"v030-{rate}.json"
        for binary, report, args in (
            (reference, before, []),
            (full, root / f"candidate-{rate}.json", ["--compare", before]),
        ):
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "eval/linxi_memory.py",
                    binary,
                    voice,
                    ROOT / "eval/linxi-listen.txt",
                    report,
                    "--rate",
                    str(rate),
                    *args,
                ],
                check=True,
                timeout=120,
            )


def smoke(root, reference=None):
    index = json.loads((DIST / "index.json").read_text())
    suffix = ".exe" if sys.platform == "win32" else ""
    runtime = "runtime-" + TARGET
    standalone = "xasr-runtime-" + TARGET
    tts, asr = index["models"]["tts"], index["models"]["asr"]
    for name in (runtime, standalone, tts, asr):
        unpack(DIST, root, name, index["assets"][name])
    full = root / runtime / ("percho-audio" + suffix)
    light = root / standalone / ("percho-xasr" + suffix)
    if reference:
        compare_linxi(reference, root / "reference", full, root / tts)
    for binary in (full, light):
        result = subprocess.check_output([binary, "version"], text=True)
        if result.strip() != f"percho-audio {index['tag'][1:]} protocol 1":
            raise ValueError(result)
        subprocess.run(
            [
                sys.executable,
                ROOT / "eval/smoke.py",
                full,
                root / tts,
                root / asr,
                binary,
            ],
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linxi-reference", type=Path)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp), options.linxi_reference)
