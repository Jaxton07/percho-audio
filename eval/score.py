"""Paired, utterance-level ASR comparisons. This is a proxy, not a listening score."""

import argparse
import json
from pathlib import Path
import re
import numpy as np

READERS = {"X-ASR": "transcripts.jsonl", "SenseVoice": "sense.jsonl"}


def units(text, lang):
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)*|[\u3400-\u9fff]", text.lower())
    return list("".join(tokens)) if lang == "zh" else tokens


def distance(a, b):
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, costs = costs, [i]
        for j, y in enumerate(b):
            costs.append(min(prev[j] + (x != y), prev[j + 1] + 1, costs[j] + 1))
    return costs[-1]


def read_lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def paired(root, variants):
    ref = json.loads((root / "fp" / "score.json").read_text())
    if not ref:
        raise ValueError("No samples")
    for r in ref:
        r["units"] = len(units(r["reference"], r["lang"]))
        r["asr"] = {}
        if not r["units"]:
            raise ValueError("Empty utterance")
    for mode in variants:
        for engine, filename in READERS.items():
            rows = read_lines(root / mode / filename)
            for expected, item in zip(ref, rows, strict=True):
                if any(item[k] != expected[k] for k in ("file", "reference")):
                    raise ValueError(f"Unpaired data in {mode}/{filename}")
                lang = expected["lang"]
                d = distance(
                    units(expected["reference"], lang), units(item["text"], lang)
                )
                expected["asr"].setdefault(engine, {})[mode] = {
                    "text": item["text"],
                    "edits": d,
                }
    return ref


def summarize(rows, variants):
    # Draw the same utterances for every model and recognizer in each replicate.
    rng = np.random.default_rng(24601)

    def by_group(group):
        ix = [r for r in rows if group in (r["lang"], r["group"])]
        n = len(ix)
        lengths = np.array([r["units"] for r in ix])
        draws = rng.integers(0, n, size=(10000, n))
        den = lengths[draws].sum(axis=1)
        summary = {"n": n, "units": int(lengths.sum())}
        for engine in READERS:
            scores = {}
            errors = {
                v: np.array([r["asr"][engine][v]["edits"] for r in ix])
                for v in variants
            }
            for mode, e in errors.items():
                diff = e - errors["fp"]
                lo, hi = np.percentile(100 * diff[draws].sum(axis=1) / den, [2.5, 97.5])
                scores[mode] = dict(
                    errors=int(e.sum()),
                    rate=round(100 * e.sum() / lengths.sum(), 3),
                    worse=int((diff > 0).sum()),
                    better=int((diff < 0).sum()),
                    perfect=int((e == 0).sum()),
                    delta_pp=round(100 * diff.sum() / lengths.sum(), 3),
                    ci95_pp=[round(lo, 3), round(hi, 3)],
                )
            summary[engine] = scores
        return summary

    return {
        group: by_group(group)
        for group in sorted({k for r in rows for k in (r["lang"], r["group"])})
    }


def repeats(root, variants):
    records = paired(root, variants)
    probes = [r for r in records if r["group"] == "repeat.anchor"]
    if len(probes) != 40 or any(
        r["reference"] != probes[0]["reference"] for r in probes
    ):
        raise ValueError("Expected 40 repeats")
    summary = {}
    for engine in READERS:
        summary[engine] = {}
        for mode in variants:
            texts = [
                "".join(units(row["asr"][engine][mode]["text"], "zh")) for row in probes
            ]
            summary[engine][mode] = {
                "exact": sum(x.startswith("最后一次测试") for x in texts),
                "ce": sum(
                    x.startswith(("最后一侧测试", "最后一册测试")) for x in texts
                ),
                "first": texts[0],
            }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--probes", nargs="*", default=[])
    a = p.parse_args()
    modes = ["fp", "am", "voc", "mix", *a.extra]
    cases = paired(a.root / "samples", modes)
    results = summarize(cases, modes)
    anchors = repeats(a.root / "reps", [*modes, *a.probes])
    a.dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("cases", cases), ("metrics", results), ("repeats", anchors)]:
        (a.dest / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        )
    for group in ("zh", "en", "mix"):
        for reader in READERS:
            r = results[group]
            print(
                group,
                reader,
                r["units"],
                [r[reader][m]["errors"] for m in modes],
                r[reader]["mix"],
            )
    for engine, results in anchors.items():
        print(engine, {m: (v["exact"], v["ce"]) for m, v in results.items()})
