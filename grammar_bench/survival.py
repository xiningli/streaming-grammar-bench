"""Gate measurement (ADR-041): what the streaming ASR does to grammar errors.

For each erroneous utterance: does the injected error survive into the transcript, word for
word (the recall ceiling of any text-based verifier)? For each clean utterance: does the ASR
change it (the source of false alarms no text model can avoid)?

    .venv/bin/python -m grammar_bench.survival
"""
from __future__ import annotations

import difflib
import json
import os
import re
from collections import Counter, defaultdict
from grammar_bench.paths import DATA, SET, TAG



def norm(text: str) -> list[str]:
    return [w for w in re.sub(r"[^\w' ]", " ", text.lower().replace("’", "'")).split() if w]


def aligned(reference: list[str], hypothesis: list[str]) -> dict[int, int]:
    """Reference index -> hypothesis index for words the ASR got exactly."""
    out = {}
    for block in difflib.SequenceMatcher(a=reference, b=hypothesis, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            out[block.a + k] = block.b + k
    return out


def kept(row: dict, ref: list[str], hyp: list[str]) -> bool:
    """Did the recognizer keep the error? Every word it depends on, from the trigger ("she" in
    "she don't") to its end, must come through exactly and in a row. Without a span (the
    natural set) only an exact transcript counts."""
    if "start" not in row:
        return ref == hyp
    context = range(min(row.get("trigger", row["start"]), row["start"]), row["end"])
    hit = aligned(ref, hyp)
    return all(i in hit for i in context) and all(hit[i] + 1 == hit[i + 1] for i in context[:-1])


def audited(corpus: dict) -> tuple[dict, int]:
    """The rows whose label the independent judge agrees with, and how many were dropped."""
    audit = json.load(open(DATA / f"audit{TAG}.json"))
    keep = {uid: r for uid, r in corpus.items() if audit.get(uid) == ("U" if r["error"] else "G")}
    return keep, len(corpus) - len(keep)


def main() -> None:
    corpus, dropped = audited({r["id"]: r for r in map(json.loads, open(DATA / f"{SET}.jsonl"))})
    traces = {t["id"]: t for t in map(json.loads, open(DATA / f"traces{TAG}.jsonl"))}
    print(f"{len(corpus)} utterances whose label the judge confirmed ({dropped} dropped)")
    survived, total, fixed = Counter(), Counter(), Counter()
    clean_changed = clean_total = 0
    errors_words = errors_total = 0
    examples = defaultdict(list)
    for uid, row in corpus.items():
        ref, hyp = norm(row["text"]), norm(traces[uid]["final"])
        matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
        edits = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal")
        errors_words += edits
        errors_total += len(ref)
        if not row["error"]:
            clean_total += 1
            if ref != hyp:
                clean_changed += 1
                if len(examples["clean"]) < 6:
                    examples["clean"].append(f"{row['text']}  ->  {traces[uid]['final']}")
            continue
        cat = row["category"]
        total[cat] += 1
        # The error lives in words [start, end) of the injected text; the source text is what a
        # "corrected" transcript would look like.
        if kept(row, ref, hyp):
            survived[cat] += 1
            continue
        fixed[cat] += norm(row["source"]) == hyp
        if len(examples[cat]) < 3:
            examples[cat].append(f"{row['text']}  ->  {traces[uid]['final']}")
    print(f"word error rate over the corpus: {errors_words / errors_total:.1%}")
    print(f"clean utterances changed by the ASR: {clean_changed}/{clean_total} = {clean_changed / clean_total:.1%}")
    print(f"{'category':20s} survived  total  rate   transcript == the uncorrupted sentence")
    for cat in sorted(total, key=lambda c: -survived[c] / total[c]):
        print(f"{cat:20s} {survived[cat]:8d} {total[cat]:6d} {survived[cat] / total[cat]:6.1%}   {fixed[cat]}")
    print(f"{'ALL':20s} {sum(survived.values()):8d} {sum(total.values()):6d} {sum(survived.values()) / sum(total.values()):6.1%}")
    for key, lines in examples.items():
        print(f"\n[{key}]")
        for line in lines:
            print("  ", line)


if __name__ == "__main__":
    main()
