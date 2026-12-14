"""The clean set (ADR-041): grammatical utterances only, to measure false alarms with a bound
tight enough to matter. Zero false alarms in 127 clean utterances still allows a rate of 3%;
in 3,000 it allows about 0.13%.

Three generators and styles, so no verifier is scored only on the kind of text it was built
from: Claude Haiku writes ordinary visitor speech, loose spoken speech (fillers, restarts,
run-ons that are still grammatical), and *hard negatives*, grammatical sentences built from
constructions a careless checker flags ("Did you read…", "I have got…", "if I were…", "an
hour", "the team are"); the local Qwen3-4B adds sentences in the corpus's own style
(`sentences.py`, sampled again with another seed). Every line is audited later (`audit.py`); only those the judge
calls grammatical are scored.

    .venv/bin/python -m grammar_bench.clean --qwen .tools/grammar_bench/qwen-clean.jsonl \
        --out grammar_bench/data/clean.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

import httpx

from grammar_bench.paths import DATA

MODEL = "claude-haiku-4-5-20251001"
TOPICS = ["the digital human itself", "the owner's work as an engineer", "music and films", "travel", "AI models",
          "the weather and seasons", "learning languages", "food and cooking", "programming", "books",
          "sports and games", "family and friends", "work and careers", "science and space", "art and drawing"]
SPEAKERS = ["a native speaker from the US", "a native speaker from the UK", "a native speaker from Australia",
            "a fluent speaker whose first language is Chinese", "a fluent speaker whose first language is Spanish",
            "a fluent speaker whose first language is Hindi", "a teenager", "a retired teacher"]
STYLES = {
    "ordinary": "ordinary questions or remarks, 5 to 18 words each",
    "spoken": ("loose spoken speech as people really talk: fillers like um, uh, you know, I mean, like; restarts; "
               "long run-on sentences joined with and or so; 6 to 25 words each. Every line must still be grammatical "
               "spoken English"),
    "hard": ("sentences that are fully grammatical but use constructions a careless grammar checker might wrongly flag: "
             "verbs whose past equals the base (read, put, cut, set, let, hit), 'have got', 'have to' plus a verb, "
             "'used to', the subjunctive ('if I were', 'I suggest he go'), 'an' before a silent h ('an hour', 'an honest'), "
             "'a' before a 'yu' or 'w' sound ('a university', 'a one-time'), collective nouns with plural verbs ('the team "
             "are'), 'data are', 'none of them is/are', 'more' with adjectives that allow it ('more clever', 'more common'), "
             "inverted questions ('Does it not…'), tag questions, ellipsis ('She does.'), 'he, like, knows', "
             "'Did you, like, see…'; 5 to 18 words each"),
}
PROMPT = (
    "Write {n} different things {speaker} might say aloud to a friendly digital human on a personal website, "
    "about {topic}. Style: {style}. Every line must be grammatical in standard spoken English. No numbers written as "
    "digits, no names of real people. Output only the lines, one per line, no numbering."
)


def ask(prompt: str) -> list[str]:
    response = httpx.post(
        "https://api.anthropic.com/v1/messages", timeout=120,
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
        json={"model": MODEL, "max_tokens": 2000, "messages": [{"role": "user", "content": prompt}]})
    response.raise_for_status()
    out = []
    for raw in response.json()["content"][0]["text"].splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", raw).strip().strip('"')
        if 3 <= len(line.split()) <= 28 and not re.search(r"\d", line) and line.isascii() and line[-1:] in ".?!":
            out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--qwen", help="sentences.py output to mix in")
    parser.add_argument("--per-style", type=int, default=650)
    parser.add_argument("--qwen-count", type=int, default=1100)
    args = parser.parse_args()

    rng = random.Random(12)
    # Never repeat a sentence the other sets already use.
    seen = {json.loads(line)["source"].lower() for name in ("corpus", "natural") for line in open(DATA / f"{name}.jsonl")}
    seen |= {json.loads(line)["text"].lower() for line in open(DATA / "sentences.jsonl")}
    rows = []
    for style, description in STYLES.items():
        made = 0
        while made < args.per_style:
            for text in ask(PROMPT.format(n=20, speaker=rng.choice(SPEAKERS), topic=rng.choice(TOPICS), style=description)):
                if text.lower() not in seen and made < args.per_style:
                    seen.add(text.lower())
                    rows.append({"text": text, "style": style, "generator": "haiku"})
                    made += 1
            print(f"{style}: {made}/{args.per_style}", flush=True)
    if args.qwen:
        qwen = [json.loads(line)["text"] for line in open(args.qwen)]
        rng.shuffle(qwen)
        fresh = [t for t in qwen if t.lower() not in seen][: args.qwen_count]
        rows += [{"text": t, "style": "corpus-like", "generator": "qwen"} for t in fresh]
        seen |= {t.lower() for t in fresh}
    rng.shuffle(rows)
    with open(args.out, "w") as out:
        for number, row in enumerate(rows):
            out.write(json.dumps({"id": f"c{number:04d}", "text": row["text"], "source": row["text"], "error": False,
                                  "category": "clean", "style": row["style"], "generator": row["generator"],
                                  "voice": rng.randrange(8), "split": "test"}) + "\n")
    print(len(rows), "clean utterances")


if __name__ == "__main__":
    main()
