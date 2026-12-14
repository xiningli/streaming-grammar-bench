"""Stream recorded speech through the streaming recognizer with word confidence.

Two sources:
  speechocean  SpeechOcean762 (read L2 English, experts' 0-10 accuracy for every word);
               --parquet points at a split of the Hugging Face copy (mispeech/speechocean762).
  corpus       this benchmark's own clips (--corpus and --audio, as transcribe.py).

Each output row is the final transcript and its words, each with the recognizer's confidence and
times. The streaming steps are the same as transcribe.py's, so the final text is the trace's.

Needs the streaming recognizer service (not in this repository, as for transcribe.py), with NeMo's
word confidence on (preserve_frame_confidence, word granularity) and a step_words method that
returns the step's final and partial text and its finalized words as (text, conf, start, end).
Runs in the streaming-ASR environment:
    .tools/asr/venv/bin/python -m grammar_bench.confidence speechocean \
        --parquet speechocean/test-00000-of-00001.parquet --out data/speechocean-test.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import os

import numpy as np


def glue(text: str, added: str) -> str:
    """In word-granularity mode a step's final text starts at a word boundary but carries no
    leading space; join with one so the last word of a step does not run into the next."""
    return f"{text} {added}" if text and added and not added[0].isspace() and not text[-1].isspace() else text + added


def stream(recognizer, number: int, audio: np.ndarray) -> tuple[str, list]:
    chunk = recognizer.chunk
    finals, words = "", []
    steps = [audio[i: i + chunk] for i in range(0, len(audio), chunk)] or [np.zeros(chunk, np.float32)]
    for index, samples in enumerate(steps):
        added, _, got = recognizer.step_words(number, samples, index == 0, False)
        finals = glue(finals, added)
        words += got
    added, partial, got = recognizer.step_words(number, np.zeros(chunk, np.float32), False, True)
    finals = glue(finals, added)
    words += got
    return " ".join(f"{finals} {partial}".split()), words


def speechocean(path: str):
    import pyarrow.parquet as pq
    import soundfile as sf

    table = pq.read_table(path)
    for index in range(table.num_rows):
        row = table.slice(index, 1).to_pylist()[0]
        audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        meta = {"id": os.path.splitext(os.path.basename(row["audio"]["path"]))[0] or f"so{index}",
                "text": row["text"], "speaker": row["speaker"], "age": row["age"],
                "accuracy": row["accuracy"],
                "ref": [{"w": w["text"], "accuracy": w["accuracy"],
                         "mispronounced": len(w["mispronunciations"] or [])} for w in row["words"]]}
        yield meta, audio, rate


def corpus(path: str, folder: str):
    import soundfile as sf

    for line in (line for name in path.split(",") for line in open(name)):
        row = json.loads(line)
        audio, rate = sf.read(os.path.join(folder, row["id"] + ".wav"), dtype="float32")
        yield {"id": row["id"]}, audio, rate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["speechocean", "corpus"])
    parser.add_argument("--parquet")
    parser.add_argument("--corpus")
    parser.add_argument("--audio")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from asr_stream.server import RATE, Recognizer

    done = set()
    if os.path.exists(args.out):  # resume an interrupted run
        kept = [line for line in open(args.out) if line.endswith("}\n")]  # drop a line cut off mid-write
        done = {json.loads(line)["id"] for line in kept}
        open(args.out, "w").writelines(kept)
    recognizer = Recognizer(confidence=True)
    recognizer.load()
    if not recognizer.ready:
        raise SystemExit(recognizer.error)
    rows = speechocean(args.parquet) if args.source == "speechocean" else corpus(args.corpus, args.audio)
    with open(args.out, "a") as out:
        for number, (meta, audio, rate) in enumerate(rows):
            if args.limit and number >= args.limit:
                break
            if meta["id"] in done:
                continue
            if rate != RATE:
                import soxr
                audio = soxr.resample(audio, rate, RATE).astype(np.float32)
            final, words = stream(recognizer, number + 1, audio)
            meta.update(final=final, words=[{"w": w, "conf": c, "start": s, "end": e} for w, c, s, e in words])
            out.write(json.dumps(meta) + "\n")
            out.flush()
            if number % 250 == 0:
                print(number, meta.get("text", ""), "->", final, flush=True)


if __name__ == "__main__":
    main()
