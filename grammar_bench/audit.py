"""Label audit (ADR-041): an independent judge (Claude Sonnet) reads every corpus sentence and
says which are ungrammatical. Clean sentences it rejects and injected errors it accepts are
dropped from evaluation. The judge is never one of the verifiers evaluated, so the audit cannot
flatter them. Needs ANTHROPIC_API_KEY in the environment.

    .venv/bin/python -m grammar_bench.audit
"""
from __future__ import annotations

import json
import os
import re

import httpx
from grammar_bench.paths import DATA, SET, TAG

# Not Haiku: Haiku writes the natural set, and a judge must not grade its own sentences.
MODEL = "claude-sonnet-5-5"
PROMPT = (
    "Below are numbered English sentences, as someone might say them aloud. For each, decide whether it is "
    "grammatical in standard spoken English. Ignore punctuation, capitalization, style and word choice; judge only "
    "grammar (agreement, verb forms, articles, comparatives, word order). Answer with one line per sentence: the "
    "number, a space, and G (grammatical) or U (ungrammatical). Nothing else.\n\n"
)


def judge(sentences: list[str]) -> list[str | None]:
    body = PROMPT + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    response = httpx.post(
        "https://api.anthropic.com/v1/messages", timeout=120,
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
        json={"model": MODEL, "max_tokens": 4000, "messages": [{"role": "user", "content": body}]},
    )
    response.raise_for_status()
    # The judge may think before it answers: read only its text blocks.
    text = "".join(block.get("text", "") for block in response.json()["content"] if block["type"] == "text")
    verdicts: list[str | None] = [None] * len(sentences)
    for number, mark in re.findall(r"^(\d+)\s+([GU])\b", text, re.M):
        if 1 <= int(number) <= len(sentences):
            verdicts[int(number) - 1] = mark
    return verdicts


def main() -> None:
    rows = [json.loads(line) for line in open(DATA / f"{SET}.jsonl")]
    out = {}
    for at in range(0, len(rows), 50):
        batch = rows[at: at + 50]
        for row, mark in zip(batch, judge([r["text"] for r in batch])):
            out[row["id"]] = mark
        print(f"{min(at + 50, len(rows))}/{len(rows)}", flush=True)
    json.dump(out, open(DATA / f"audit{TAG}.json", "w"))
    clean_rejected = [r for r in rows if not r["error"] and out[r["id"]] == "U"]
    error_accepted = [r for r in rows if r["error"] and out[r["id"]] == "G"]
    missing = [r for r in rows if out[r["id"]] is None]
    print(f"clean judged ungrammatical: {len(clean_rejected)}; injected judged grammatical: {len(error_accepted)}; unjudged: {len(missing)}")
    for r in clean_rejected[:8]:
        print("  clean U:", r["text"])
    for r in error_accepted[:8]:
        print("  error G:", r["category"], "|", r["text"])


if __name__ == "__main__":
    main()
