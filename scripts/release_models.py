"""Pin Mili's bilingual Linxi voice and reuse the exact v0.2.0 ASR archive."""

import json
import shutil
import time
from urllib.request import urlopen

from release import DIST, ROOT, digest, model

MILI_REV = "0ec52ade9702862e980d4bb3e08169532c56e899"
MILI_ROOT = f"https://huggingface.co/kevinzhow/mili-tts/resolve/{MILI_REV}"
PREVIOUS_INDEX = "c3abc514f88d2e27146e2dce1005fafb9cd5882d6c0fee7c58cbf39805c841f2"


def voice_pack():
    voice = DIST / "mili-linxi"
    voice.mkdir(exist_ok=True)
    pins = json.loads((ROOT / "models/mili-linxi.json").read_text())
    for name, sha in pins.items():
        path = voice / name
        folder = "mili-yomi-zh" if name.startswith("mili-yomi-") else "mili-tts-zh-en"
        if not path.exists():
            for attempt in range(3):
                try:
                    with urlopen(f"{MILI_ROOT}/{folder}/{name}", timeout=60) as res:
                        data = res.read(8_000_001)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            if len(data) > 8_000_000:
                raise ValueError(name)
            path.write_bytes(data)
        if digest(path) != sha:
            raise ValueError(f"unexpected Mili weights: {name}")
    model("mili-linxi", voice)


def reuse_dictation(source):
    index = source / "index.json"
    if digest(index) != PREVIOUS_INDEX:
        raise ValueError("unexpected v0.2.0 index")
    name = "x-asr-mixed"
    row = json.loads(index.read_text())["assets"][name]
    archive = source / f"{name}.tar.gz"
    if digest(archive) != row["digest"]:
        raise ValueError("unexpected v0.2.0 ASR archive")
    shutil.copyfile(archive, DIST / archive.name)
    (DIST / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    reuse_dictation(DIST / "original")
    voice_pack()
