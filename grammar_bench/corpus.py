"""Assemble the labelled corpus: erroneous and clean utterances from disjoint sentences.

    .venv/bin/python -m grammar_bench.corpus --sentences grammar_bench/data/sentences.jsonl --out grammar_bench/data/corpus.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from grammar_bench.inject import INJECTORS

# Voices for the synthesizer: designed voices, none cloned from a real person, several of them non-native, because a
# visitor who makes grammar errors is more often speaking a second language.
VOICES = [
    "A young adult woman with a clear American accent, speaking casually at a normal pace.",
    "A middle-aged man with a British accent, calm and measured.",
    "A young man with a noticeable Chinese accent speaking English, slightly hesitant.",
    "A woman in her thirties with an Indian English accent, friendly and quick.",
    "An older man with a Spanish accent speaking English, warm and slow.",
    "A teenage girl with an American accent, upbeat and fast.",
    "A man in his twenties with a German accent speaking English, precise.",
    "A woman with a Japanese accent speaking English, soft and careful.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-category", type=int, default=80)
    parser.add_argument("--clean", type=int, default=640)
    args = parser.parse_args()

    rng = random.Random(41)
    sentences = [json.loads(line)["text"] for line in open(args.sentences)]
    rng.shuffle(sentences)
    used: set[int] = set()
    rows = []
    per = Counter()
    # Rarest categories first, so they are not starved by sentences the common ones also fit.
    order = sorted(INJECTORS, key=lambda name: sum(INJECTORS[name](s.split(), random.Random(0)) is not None for s in sentences))
    for name in order:
        for index, text in enumerate(sentences):
            if per[name] >= args.per_category:
                break
            if index in used:
                continue
            made = INJECTORS[name](text.split(), rng)
            if made is None:
                continue
            used.add(index)
            per[name] += 1
            rows.append({"text": " ".join(made.words), "source": text, "error": True, "category": name,
                         "start": made.start, "end": made.end, "decidable_at": made.decidable_at,
                         "trigger": made.trigger})
    clean = [i for i in range(len(sentences)) if i not in used][: args.clean]
    for index in clean:
        rows.append({"text": sentences[index], "source": sentences[index], "error": False, "category": "clean"})
    rng.shuffle(rows)
    for number, row in enumerate(rows):
        row["id"] = f"u{number:04d}"
        row["voice"] = number % len(VOICES)
        # Held-out split by sentence: threshold fitting never sees the test utterances.
        row["split"] = "test" if number % 5 == 0 else ("dev" if number % 5 == 1 else "train")
    with open(args.out, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(len(rows), "utterances;", dict(per), "clean", len(clean))


if __name__ == "__main__":
    main()
