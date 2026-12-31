"""Derive the two CPU packs from the pinned v0.1.0 release."""

import json
import tarfile
from pathlib import Path

from release import DIST, digest, models
from speech.prepare_matcha import prepare as prepare_voice
from speech.prepare_xasr_rust import prepare as prepare_dictation


def build(source: Path):
    index = source / "index.json"
    expected = "ae651a60a86c961f69cd0e45a359361d321e2774f35f2982c07e43358c0c275b"
    if digest(index) != expected:
        raise ValueError("unexpected v0.1.0 index")
    assets = json.loads(index.read_text())["assets"]
    for name in ("matcha-calibrated8", "x-asr-480"):
        archive = source / (name + ".tar.gz")
        if digest(archive) != assets[name]["digest"]:
            raise ValueError(name)
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
    voice = source / "matcha-cpu"
    dictation = source / "x-asr-mixed"
    prepare_voice(source / "matcha-calibrated8", voice)
    prepare_dictation(source / "x-asr-480", dictation, mixed=True)
    models(voice, dictation)


if __name__ == "__main__":
    build(DIST / "original")
