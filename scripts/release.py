"""Prepare verified native dependencies and package protocol v1 artifacts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
ARCH = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
NATIVE = {
    "darwin": "osx-" + ARCH,
    "linux": "linux-" + ("aarch64" if ARCH == "arm64" else ARCH),
    "win32": "win-" + ARCH,
}[sys.platform]
TARGET = sys.platform + "-" + ARCH


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native():
    items = (
        line.split()
        for line in (ROOT / "scripts/native-checksums.txt").read_text().splitlines()
    )
    ((asset, expected),) = [row for row in items if f"-{NATIVE}-static-" in row[0]]
    path = DIST / asset
    if not path.exists():
        url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/{asset}"
        with urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    if "sha256:" + digest(path) != expected:
        raise ValueError("native library checksum mismatch")


def package(name, files):
    archive = DIST / f"{name}.tar.gz"
    files = dict(files)
    for path in [
        ROOT / "LICENSE",
        ROOT / "NOTICE.md",
        *sorted((ROOT / "licenses").glob("*.txt")),
    ]:
        if (
            name.startswith("runtime-")
            or path.name == "Apache-2.0.txt"
            or path.name == "NOTICE.md"
        ):
            files[path.name] = path
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
        ) as gz,
        tarfile.open(mode="w|", fileobj=gz) as tar,
    ):
        for key, path in sorted(files.items()):
            if not path.is_file() or path.is_symlink() or key != path.name:
                raise ValueError(key)
            item = tarfile.TarInfo(f"{name}/{key}")
            item.size = path.stat().st_size
            item.mode = 0o755 if key.startswith("percho-audio") else 0o644
            with path.open("rb") as f:
                tar.addfile(item, f)
    row = dict(
        name=name,
        bytes=archive.stat().st_size,
        digest=digest(archive),
        files={key: digest(path) for key, path in sorted(files.items())},
    )
    (DIST / (name + ".json")).write_text(json.dumps(row, indent=2) + "\n")


def runtime():
    binary = (
        ROOT
        / "target/release"
        / ("percho-audio.exe" if sys.platform == "win32" else "percho-audio")
    )
    subprocess.run([binary, "version"], check=True)
    package("runtime-" + TARGET, {binary.name: binary})


def models(tts, asr):
    for key, path in [("matcha-calibrated8", tts), ("x-asr-480", asr)]:
        expected = json.loads((ROOT / "models" / (key + ".json")).read_text())
        for file, sha in expected.items():
            if digest(path / file) != sha:
                raise ValueError(f"Unexpected {key} asset {file}")
        package(key, {file: path / file for file in expected})


def index():
    assets = {}
    for file in sorted(DIST.glob("*.json")):
        if file.name == "index.json":
            continue
        row = json.loads(file.read_text())
        if row["name"] != file.stem or row["digest"] != digest(
            DIST / (file.stem + ".tar.gz")
        ):
            raise ValueError(file)
        assets[file.stem] = row
    release = dict(protocol=1, tag="v0.1.0", assets=assets)
    (DIST / "index.json").write_text(json.dumps(release, indent="\t") + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["native", "runtime", "models", "index"])
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args()
    DIST.mkdir(exist_ok=True)
    globals()[args.task](*args.folders)
