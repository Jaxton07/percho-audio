"""Verify a platform's archives and exercise both workers before publication."""

import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from release import DIST, ROOT, TARGET, digest


def smoke(root):
    index = json.loads((DIST / "index.json").read_text())
    suffix = ".exe" if sys.platform == "win32" else ""
    runtime = "runtime-" + TARGET
    standalone = "xasr-runtime-" + TARGET
    tts, asr = index["models"]["tts"], index["models"]["asr"]
    for name in (runtime, standalone, tts, asr):
        info = index["assets"][name]
        archive = DIST / (name + ".tar.gz")
        if archive.stat().st_size != info["bytes"] or digest(archive) != info["digest"]:
            raise ValueError(name)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        files = {p.name: digest(p) for p in (root / name).iterdir()}
        if files != info["files"]:
            raise ValueError(f"invalid {name} files")
    full = root / runtime / ("percho-audio" + suffix)
    light = root / standalone / ("percho-xasr" + suffix)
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
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
