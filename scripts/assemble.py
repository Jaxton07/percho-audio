"""Verify staged parts and CI archives and rebuild unchanged X-ASR files upstream."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from release import DIST, ROOT, digest, package

SOURCE = (
    "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
)
SHA = "fa5f63d618e5a01526e275a358bb7772e403f84808a4769fba52cffd8160bf74"


def rebuild_asr():
    url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{SOURCE}.tar.bz2"
    archive = DIST / "source.tar.bz2"
    subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", archive], check=True)
    if digest(archive) != SHA:
        raise ValueError("X-ASR source archive changed")
    files = {}
    with tarfile.open(archive) as tar:
        for name, expected in json.loads(
            (ROOT / "models/x-asr-480.json").read_text()
        ).items():
            path = DIST / name
            with tar.extractfile(f"{SOURCE}/{name}") as src, path.open("xb") as out:
                shutil.copyfileobj(src, out)
            if digest(path) != expected:
                raise ValueError(name)
            files[name] = path
    package("x-asr-480", files)
    return json.loads((DIST / "x-asr-480.json").read_text())


def assemble(staging, tag):
    index = json.loads((staging / "index.json").read_text())
    if index["tag"] != tag or index["protocol"] != 1:
        raise ValueError("wrong version")
    DIST.mkdir(exist_ok=True)
    asr = rebuild_asr()
    if asr["files"] != index["assets"]["x-asr-480"]["files"]:
        raise ValueError("X-ASR content mismatch")
    # The gzip stream can differ across zlib versions.
    index["assets"]["x-asr-480"] = asr
    for key, meta in index["assets"].items():
        if Path(key).name != key or meta["name"] != key:
            raise ValueError(key)
        path = DIST / (key + ".tar.gz")
        if key != "x-asr-480":
            if (staging / path.name).is_file():
                shutil.copyfile(staging / path.name, path)
            else:
                with path.open("xb") as out:
                    for part in sorted(staging.glob(key + ".part*")):
                        with part.open("rb") as src:
                            shutil.copyfileobj(src, out)
        if path.stat().st_size != meta["bytes"] or digest(path) != meta["digest"]:
            raise ValueError(f"missing or invalid {key}")
        print(key, meta["bytes"], meta["digest"])
    (DIST / "index.json").write_text(json.dumps(index, indent="\t") + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("tag")
    args = parser.parse_args()
    assemble(args.staging, args.tag)
