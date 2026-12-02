"""End-to-end latency benchmark for Whisper: WAV bytes in, transcript out.

Usage (from python/):
    venv/bin/python scripts/whisper_bench.py CLIP.wav --model whisper-base --beam 5 --runs 5

Timed per run: WAV decode + resample, log-mel, encoder, beam-search decoder.
Excluded: model loading and one warmup run (which compiles the kernels).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from audio import read_wav
from whisper_runtime import LoadedWhisper

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("clip")
    p.add_argument("--model", default="whisper-base")
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--language", default="en")
    args = p.parse_args()

    model_dir = DATA / "weights" / args.model
    t0 = time.perf_counter()
    model = LoadedWhisper(args.model, model_dir)
    load_s = time.perf_counter() - t0
    audio_bytes = Path(args.clip).read_bytes()

    def once() -> dict:
        t = time.perf_counter()
        samples = read_wav(audio_bytes)
        out = model.transcribe_samples(samples, args.language, beam=args.beam)
        out["latency_ms"] = round((time.perf_counter() - t) * 1000, 1)
        return out

    once()  # warmup: kernel compilation
    runs = [once() for _ in range(args.runs)]
    lat = [r["latency_ms"] for r in runs]
    print(json.dumps({
        "model": args.model,
        "beam": args.beam,
        "clip_seconds": runs[0]["duration"],
        "load_s": round(load_s, 2),
        "latency_ms": {"median": round(statistics.median(lat), 1), "min": min(lat), "max": max(lat)},
        "runs_ms": lat,
        "text": runs[0]["text"],
    }, indent=2))


if __name__ == "__main__":
    main()
