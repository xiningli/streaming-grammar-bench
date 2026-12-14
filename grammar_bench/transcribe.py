"""Stream every corpus utterance through the production streaming recognizer (asr_stream/,
ADR-039) and record what a monitor would have seen: the transcript after each chunk, with the
time it was known. These traces are the replayable event log of ADR-041.

Runs in the streaming-ASR environment:
    .tools/asr/venv/bin/python -m grammar_bench.transcribe --corpus grammar_bench/data/corpus.jsonl \
        --audio .tools/grammar_bench/audio --out grammar_bench/data/traces.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def speech_end(audio: np.ndarray, rate: int) -> float:
    """When the voice stops: the end of the last 20 ms frame within 30 dB of the loudest one.
    The synthesizer adds silence of its own, so the padding is no measure of it."""
    frame = rate // 50
    rms = np.sqrt(np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, axis=1))
    voiced = np.nonzero(rms > rms.max() * 10 ** (-30 / 20))[0]
    return round((voiced[-1] + 1) * frame / rate, 3) if len(voiced) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import soundfile as sf

    from asr_stream.server import RATE, Recognizer

    recognizer = Recognizer()
    recognizer.load()
    chunk = recognizer.chunk
    rows = [json.loads(line) for line in open(args.corpus)]
    with open(args.out, "w") as out:
        for number, row in enumerate(rows):
            audio, rate = sf.read(os.path.join(args.audio, row["id"] + ".wav"), dtype="float32")
            assert rate == RATE
            stream = number + 1
            finals, events, shown = "", [], ""
            steps = [audio[i: i + chunk] for i in range(0, len(audio), chunk)]
            for index, samples in enumerate(steps):
                last = index == len(steps) - 1
                if len(samples) < chunk:
                    samples = np.pad(samples, (0, chunk - len(samples)))
                began = time.perf_counter()
                added, partial = recognizer.step(stream, samples, index == 0, False)
                spent = time.perf_counter() - began
                finals += added
                text = " ".join(f"{finals} {partial}".split())
                if text != shown:
                    shown = text
                    # Known when the chunk had been heard *and* the recognizer had run on it.
                    events.append({"t": round((index + 1) * chunk / RATE + spent, 3), "text": text})
            began = time.perf_counter()
            added, partial = recognizer.step(stream, np.zeros(chunk, np.float32), False, True)
            end_t = round(len(steps) * chunk / RATE + time.perf_counter() - began, 3)
            finals += added
            final = " ".join(f"{finals} {partial}".split())
            out.write(json.dumps({"id": row["id"], "events": events, "final": final, "end_t": end_t,
                                  "speech_end": speech_end(audio, RATE), "duration": round(len(audio) / RATE, 2)}) + "\n")
            if number % 100 == 0:
                print(number, row["text"], "->", final, flush=True)


if __name__ == "__main__":
    main()
