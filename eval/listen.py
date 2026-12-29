"""Create an offline, side-by-side review from completed runs and paired scores."""

import argparse
from pathlib import Path
import json
from shutil import copyfile
import wave


def copy_part(src, dest):
    with wave.open(str(src), "rb") as f:
        if f.getframerate() != 16000 or f.getnchannels() != 1 or not f.getnframes():
            raise ValueError(f"Unexpected audio {src}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    copyfile(src, dest)


def build(root, out):
    rows = json.loads((out / "cases.json").read_text())
    anchor = rows[0]["reference"]
    modes = ["mix", "fp"]
    if "calibrated8" in rows[0]["asr"]["X-ASR"]:
        modes.append("calibrated8")
    extra = []
    for reader, name in [("SenseVoice", "sense"), ("X-ASR", "transcripts")]:
        for mode in modes:
            path = root / "reps" / mode / (name + ".jsonl")
            source = path.read_text().splitlines()[16:]
            for i, line in enumerate(source):
                item = json.loads(line)
                if len(extra) == i:
                    extra.append(
                        {
                            "reference": anchor,
                            "group": "repeat",
                            "file": item["file"],
                            "asr": {},
                        }
                    )
                row = extra[i]
                if row["file"] != item["file"] or item["reference"] != anchor:
                    raise ValueError("Mismatched repeat")
                row["asr"].setdefault(reader, {})[mode] = {"text": item["text"]}
    compact = []
    for row in extra + rows:
        ident = len(compact)
        source = "reps" if row["group"] == "repeat" else "samples"
        diff = [
            e["mix"].get("edits", 0) - e["fp"].get("edits", 0)
            for e in row["asr"].values()
        ]
        compact.append(
            {
                "id": ident,
                "text": row["reference"],
                "group": row["group"],
                "alert": min(diff) > 0,
                "changed": max(diff) > 0,
                "newalert": source == "samples"
                and "calibrated8" in modes
                and all(
                    e["calibrated8"]["edits"] > e["fp"]["edits"]
                    for e in row["asr"].values()
                ),
                "asr": {
                    k: {m: v[m]["text"] for m in modes} for k, v in row["asr"].items()
                },
            }
        )
        for m in modes:
            copy_part(
                root / source / m / row["file"], out / "clips" / m / f"{ident}.wav"
            )
    page = Path(__file__).with_name("listen.html").read_text()
    payload = json.dumps(compact, ensure_ascii=False).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("/*DATA*/[]", payload))
    print(
        len(compact),
        "pairs",
        sum(row["alert"] for row in compact),
        "flagged by both readers",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    build(args.root, args.dest)
