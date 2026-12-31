"""Measure one native Linxi worker, checking each complete PCM reply against a reference."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from smoke import call


def requests(path, rate, speed):
    lang = "zh"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("[") and line.endswith("]"):
            lang = "en" if line.startswith("[en") else "zh"
        elif line.strip():
            yield dict(text=line, lang=lang, speed=speed, sampleRate=rate)


def windows_peak(worker):
    """Query the process high-water mark, including peaks between replies."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    query = ctypes.WinDLL("kernel32", use_last_error=True).K32GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    # CPython's Popen owns the process handle until the object is released.
    if not query(int(worker._handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def measure(binary, pack, inputs):
    if sys.platform not in ("darwin", "linux", "win32"):
        raise RuntimeError("unsupported platform for peak memory measurement")
    rows = []
    start = time.perf_counter()
    with subprocess.Popen(
        [binary, "tts", pack], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        for request in inputs:
            frame = json.dumps(request, ensure_ascii=False).encode()
            before = time.perf_counter() if rows else start
            pcm = call(worker, frame)
            elapsed = time.perf_counter() - before
            if not pcm or len(pcm) % 4:
                raise ValueError(f"invalid audio at request {len(rows) + 1}")
            rows.append(
                dict(
                    request=request,
                    ms=round(elapsed * 1000, 3),
                    samples=len(pcm) // 4,
                    sha256=hashlib.sha256(pcm).hexdigest(),
                )
            )
        if sys.platform == "win32":
            # Keep the handle open through teardown. Also read while the
            # worker is alive in case Windows clears counters on exit.
            live_peak = windows_peak(worker)
            worker.stdin.close()
            worker.wait()
            try:
                rss = max(live_peak, windows_peak(worker))
            except OSError as exc:
                print(f"PeakWorkingSetSize at final reply (exit query failed: {exc})")
                rss = live_peak
        else:
            worker.stdin.close()
            _, status, usage = os.wait4(worker.pid, 0)
            worker.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if worker.returncode:
            raise RuntimeError(f"worker exited with status {worker.returncode}")
    if rss <= 0:
        raise RuntimeError("worker returned no peak memory data")
    warm = sorted(row["ms"] for row in rows[1:])
    duration = sum(r["samples"] / r["request"]["sampleRate"] for r in rows)
    stats = dict(
        count=len(rows),
        rss_bytes=rss,
        cold_ms=rows[0]["ms"],
        audio_s=round(duration, 3),
        rtf=round(sum(r["ms"] for r in rows) / 1000 / duration, 5),
    )
    if warm:
        stats.update(
            warm_n=len(warm),
            warm_p50_ms=statistics.median(warm),
            warm_p95_ms=warm[math.ceil(0.95 * len(warm)) - 1],
        )
    return dict(stats=stats, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--rate", type=int, choices=(16000, 24000), default=24000)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if not 0.8 <= args.speed <= 1.2 or args.repeat < 1:
        parser.error("speed must be 0.8 to 1.2 and repeat must be positive")
    if args.compare and args.compare.resolve() == args.output.resolve():
        parser.error("choose a separate output file for the comparison")
    inputs = list(requests(args.corpus, args.rate, args.speed)) * args.repeat
    if not inputs:
        parser.error("no utterances")
    report = measure(args.binary.resolve(), args.pack, inputs)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report["stats"])
    if args.compare:
        old = json.loads(args.compare.read_text(encoding="utf-8"))
        if [r["request"] for r in old["rows"]] != inputs:
            raise SystemExit("reference input mismatch")
        diff = [
            i
            for i, (a, b) in enumerate(zip(old["rows"], report["rows"]), 1)
            if (a["samples"], a["sha256"]) != (b["samples"], b["sha256"])
        ]
        print(
            "RSS ratio",
            round(report["stats"]["rss_bytes"] / old["stats"]["rss_bytes"], 4),
        )
        if diff:
            raise SystemExit(f"PCM changed on {len(diff)} requests: {diff[:12]}")
        print("All PCM digests match")


if __name__ == "__main__":
    main()
