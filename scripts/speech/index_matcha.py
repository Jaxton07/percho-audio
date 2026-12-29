"""Index the complete pronunciation lexicon for the Matcha tokens benchmark."""

import argparse
from pathlib import Path
from shutil import copyfile
from struct import pack


def index(source, destination):
    # Binary layout: word count, uint32 offsets, variable-length records.
    # A record starts with the UTF-8 key and NUL, then the token IDs as varints.
    tokens = dict(
        line.rsplit(" ", 1) for line in (source / "tokens.txt").read_text().splitlines()
    )
    rows = {}
    for line in (source / "lexicon.txt").read_text().splitlines():
        if not line.strip():
            continue
        key, *phones = line.split()
        encoded = bytearray(key.encode() + b"\0")
        for phone in phones:
            code = int(tokens[phone])
            if code >= 16384:
                raise ValueError("Expected Matcha token IDs")
            if code >= 128:
                encoded.append((code & 127) | 128)
                code >>= 7
            encoded.append(code)
        if key in rows or not phones:
            raise ValueError(f"Invalid entry {key}")
        rows[key] = encoded
    offsets = [0]
    data = bytearray()
    for key in sorted(rows):
        data.extend(rows[key])
        offsets.append(len(data))
    destination.mkdir(parents=True)
    with (destination / "lexicon.bin").open("xb") as f:
        f.write(pack("<I", len(rows)))
        f.write(pack(f"<{len(offsets)}I", *offsets))
        f.write(data)
    for name in ("tokens.txt", "model-steps-3.onnx", "vocos-16khz-univ.onnx"):
        copyfile(source / name, destination / name)
    print(
        len(rows),
        "entries",
        sum(p.stat().st_size for p in destination.iterdir()),
        "bytes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    index(args.source, args.destination)
