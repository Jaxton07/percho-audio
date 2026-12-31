"""Round trip two synthetic sentences through framed CPU workers, with no microphone."""

from pathlib import Path
from subprocess import Popen, PIPE
from struct import pack, unpack
import sys
from array import array
from math import isfinite
import json


def call(proc, frame):
    proc.stdin.write(pack("<I", len(frame)) + frame)
    proc.stdin.flush()
    (size,) = unpack("<I", proc.stdout.read(4))
    assert size < 12000000
    result = proc.stdout.read(size)
    assert len(result) == size
    return result


def test(binary, voice, recognition, asr_binary=None):
    with (
        Popen([binary, "tts", voice], stdin=PIPE, stdout=PIPE) as tts,
        Popen(
            [asr_binary or binary, "asr", recognition], stdin=PIPE, stdout=PIPE
        ) as asr,
    ):
        mili = (voice / "mili-yomi-zh-q4_1.gguf").is_file()
        for lang, text in [
            ("zh", "你好，欢迎使用语音朗读。"),
            ("en", "Good morning, how are you today?"),
        ]:
            pcm = call(tts, json.dumps(dict(text=text, lang=lang, speed=0.95)).encode())
            assert len(pcm) > 16000 and len(pcm) % 4 == 0
            if mili:
                request = dict(text=text, lang=lang, speed=0.95, sampleRate=24000)
                native = array("f", call(tts, json.dumps(request).encode()))
                if sys.byteorder == "big":
                    native.byteswap()
                assert abs(len(native) * 2 - (len(pcm) // 4) * 3) <= 1
                assert all(map(isfinite, native)) and max(map(abs, native)) > 0.01
                print("Linxi 24 kHz", lang, round(len(native) / 24000, 2))
            assert call(asr, b"start") == b""
            for i in range(0, len(pcm), 8192):
                call(asr, pcm[i : i + 8192])
            transcript = call(asr, b"finish").decode()
            print(lang, round(len(pcm) / 64000, 2), transcript)
            assert transcript.strip()
        for proc in (tts, asr):
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0


if __name__ == "__main__":
    test(*map(Path, sys.argv[1:]))
