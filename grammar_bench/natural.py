"""Out-of-distribution test set (ADR-041): errors a learner might really make, written by a
different generator (Claude Haiku) than the rule-based injector the detectors were trained on,
plus clean sentences from the same prompt. Labels are audited later by grammar_bench.audit.

    .venv/bin/python -m grammar_bench.natural --out grammar_bench/data/natural.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random

import httpx

MODEL = "claude-haiku-4-5-20251001"
PROMPT = (
    "Write {n} short things a visitor might say aloud to a friendly digital human on a personal website: questions "
    "or remarks about {topic}. Each 6 to 16 words. The speaker is an English learner whose first language is "
    "{l1}. Make exactly {bad} of them contain one natural grammar mistake typical of such a speaker (any kind: "
    "verb forms, agreement, articles, prepositions, word order, plurals, tense), and the rest fully correct. "
    "Output JSON lines only, one per sentence: {{\"text\": ..., \"error\": true|false}}."
)
TOPICS = ["the digital human itself", "the owner's work as an engineer", "music and films", "travel", "AI models",
          "the weather and seasons", "learning languages", "food and cooking", "programming", "books"]
L1 = ["Chinese", "Spanish", "Japanese", "Hindi", "German", "Arabic", "Portuguese", "Korean", "Russian", "French"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=40)
    args = parser.parse_args()
    rng = random.Random(7)
    rows, seen = [], set()
    for round_ in range(args.rounds):
        body = PROMPT.format(n=12, bad=6, topic=rng.choice(TOPICS), l1=rng.choice(L1))
        response = httpx.post(
            "https://api.anthropic.com/v1/messages", timeout=120,
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json={"model": MODEL, "max_tokens": 1500, "temperature": 1.0, "messages": [{"role": "user", "content": body}]})
        response.raise_for_status()
        for line in response.json()["content"][0]["text"].splitlines():
            try:
                item = json.loads(line.strip().rstrip(","))
            except ValueError:
                continue
            text = str(item.get("text", "")).strip()
            if 4 <= len(text.split()) <= 20 and text.lower() not in seen and isinstance(item.get("error"), bool):
                seen.add(text.lower())
                rows.append({"text": text, "source": text, "error": item["error"],
                             "category": "natural" if item["error"] else "clean"})
    rng.shuffle(rows)
    with open(args.out, "w") as out:
        for number, row in enumerate(rows):
            row.update(id=f"n{number:04d}", voice=number % 8, split="test")
            out.write(json.dumps(row) + "\n")
    print(len(rows), "sentences;", sum(r["error"] for r in rows), "with an error")


if __name__ == "__main__":
    main()
