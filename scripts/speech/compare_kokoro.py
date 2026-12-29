"""Paired checks for Kokoro and Matcha. Smaller deltas mean closer, not better."""

from pathlib import Path
import argparse
import json
import wave
import numpy as np


def log_mel(wave, rate=24000):
    # 40 ms Hann, 10 ms hop, 64 triangular mel filters. Fixed reference
    # and floor keep the same absolute scale across every generated utterance.
    length = rate // 25
    frames = np.lib.stride_tricks.sliding_window_view(wave, length)[:: rate // 100]
    spec = np.abs(np.fft.rfft(frames * np.hanning(length), n=1024)) ** 2
    bins = np.fft.rfftfreq(1024, 1 / rate)
    edges = 700 * (
        np.exp(
            np.linspace(np.log1p(60 / 700), np.log1p(min(rate / 2, 10000) / 700), 66)
        )
        - 1
    )
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    filt = np.maximum(
        0,
        np.minimum((bins - left) / (center - left), (right - bins) / (right - center)),
    )
    return 10 * np.log10(np.maximum(spec @ filt.T / (length**2), 1e-9))


def spectral_delta(a, b, rate=24000, band=20):
    # Per-frame absolute dB distance along a bounded monotone path.
    x, y = log_mel(a, rate), log_mel(b, rate)
    steps = np.zeros((len(x) + 1, len(y) + 1), dtype=int)
    cost = np.full(steps.shape, np.inf)
    cost[0, 0] = 0
    for i, frame in enumerate(x, 1):
        lo, hi = max(1, i - band), min(len(y), i + band)
        distances = np.abs(frame - y[lo - 1 : hi]).mean(axis=1)
        for j, d in enumerate(distances, lo):
            u, v = min(
                ((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda ij: cost[ij]
            )
            cost[i, j] = d + cost[u, v]
            steps[i, j] = 1 + steps[u, v]
    if not np.isfinite(cost[-1, -1]):
        raise ValueError(f"Duration difference exceeds {band * 10} ms")
    return float(cost[-1, -1] / steps[-1, -1])


def read_matcha(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        return (
            np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
            / 32768
        )


def compare(ref, variant, matcha=False):
    def texts(path):
        return [
            s["text"] for s in json.loads((path / "results.json").read_text())["parts"]
        ]

    inputs = texts(ref)
    if not inputs or inputs != texts(variant):
        raise ValueError("Missing or unpaired input texts")
    summary = []
    for i in range(len(inputs)):
        rate, band = (16000, 40) if matcha else (24000, 20)
        a, b = (
            read_matcha(path / f"{i}.wav")
            if matcha
            else np.fromfile(path / f"{i}.f32", np.float32)
            for path in (ref, variant)
        )
        same = a.tobytes() == b.tobytes()
        summary.append(
            (
                same,
                abs(len(a) - len(b)) * 1000 / rate,
                0 if same else spectral_delta(a, b, rate, band),
            )
        )
    return np.array(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    parser.add_argument(
        "--matcha",
        action="store_true",
        help="Compare 16 kHz WAVs with a 400 ms alignment band",
    )
    args = parser.parse_args()
    for v in args.variants:
        result = compare(args.ref, v, args.matcha)
        print(
            v,
            "equal",
            int(result[:, 0].sum()),
            "/",
            len(result),
            "mean |duration delta| ms",
            round(result[:, 1].mean(), 2),
            "aligned mean log-mel delta dB",
            round(result[:, 2].mean(), 3),
        )
