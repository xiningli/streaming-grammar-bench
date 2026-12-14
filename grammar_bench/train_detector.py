"""Train the prefix-aware grammar detector (ADR-041) on Tatoeba sentences (CC BY 2.0 FR) with
injected errors, from google/electra-large-discriminator (Apache-2.0).

What makes it a *streaming* detector is the labels. Every sentence is cut into prefixes, as a
streaming transcript is seen, and a word is labelled incorrect only if the prefix already
reaches the word that makes the error decidable. Most prefixes are unfinished and correct, so
the model learns that "not finished yet" is not "wrong" — the false alarms the essay-trained
detector raised. Text is put in the recognizer's style: no punctuation, hyphens as spaces.

    .venv/bin/python -m grammar_bench.train_detector --out .tools/grammar_bench/models/full
    .venv/bin/python -m grammar_bench.train_detector --out .tools/grammar_bench/models/no-agreement \
        --exclude do_agreement be_agreement third_person modal_form
"""
from __future__ import annotations

import argparse
import bz2
import json
import os
import random
import re
import time
import urllib.request

from grammar_bench.inject import INJECTORS
from grammar_bench.paths import DATA, WORK

TATOEBA = WORK / "tatoeba" / "eng_sentences.tsv.bz2"


def spoken(word: str) -> list[str]:
    """One written word as the recognizer writes it: no punctuation, hyphens as spaces."""
    return [p for p in (re.sub(r"[^\w']", "", part) for part in word.replace("’", "'").split("-")) if p]


def sentences(limit: int, rng: random.Random, exclude: set[str]) -> list[str]:
    # Never train on the evaluation corpus's own sentences.
    held_out = {json.loads(line)["source"].lower() for line in open(DATA / "corpus.jsonl")}
    pool = []
    with bz2.open(TATOEBA, "rt") as handle:
        for line in handle:
            text = line.rstrip("\n").split("\t")[-1]
            words = text.split()
            if 4 <= len(words) <= 18 and text.isascii() and not re.search(r"\d", text) and text.lower() not in held_out:
                pool.append(text)
    rng.shuffle(pool)
    return pool[:limit]


def examples(texts: list[str], rng: random.Random, exclude: set[str]) -> list[tuple[list[str], list[int]]]:
    names = [n for n in INJECTORS if n not in exclude]
    out = []
    for text in texts:
        words = text.split()
        labels = [0] * len(words)
        decidable = None
        if rng.random() < 0.5:
            for name in rng.sample(names, len(names)):
                made = INJECTORS[name](words, rng)
                if made:
                    words, decidable = made.words, made.decidable_at
                    labels = [1 if made.start <= i < made.end else 0 for i in range(len(words))]
                    break
        clean, spread, last = [], [], {}
        for i, word in enumerate(words):
            for part in spoken(word):
                clean.append(part)
                spread.append(labels[i])
            last[i] = len(clean) - 1
        labels = spread
        if decidable is not None:
            decidable = last[decidable]
        n = len(clean)
        cuts = {n} | {rng.randint(1, n) for _ in range(2)}
        if decidable is not None:
            cuts |= {decidable, decidable + 1}  # the edge: just before and just after it is decidable
        for cut in sorted(c for c in cuts if 1 <= c <= n):
            visible = decidable is not None and cut > decidable
            out.append((clean[:cut], labels[:cut] if visible else [0] * cut))
    rng.shuffle(out)
    return out


def site_busy() -> bool:
    """True while another job needs the GPU: training then waits. Set BENCHMARK_BUSY_URL to a JSON
    endpoint answering {"busy": true|false}; unset, the GPU is never considered busy."""
    url = os.environ.get("BENCHMARK_BUSY_URL")
    if not url:
        return False
    try:
        state = json.loads(urllib.request.urlopen(url, timeout=3).read())
        return bool(state.get("busy"))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", default="google/electra-large-discriminator")
    parser.add_argument("--sentences", type=int, default=80_000)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    rng = random.Random(41)
    torch.manual_seed(args.seed)
    exclude = set(args.exclude)
    data = examples(sentences(args.sentences, rng, exclude), rng, exclude)
    positives = sum(any(l) for _, l in data)
    print(f"{len(data)} prefixes, {positives} with a decidable error; excluded {sorted(exclude) or 'none'}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base, num_labels=2, id2label={0: "CORRECT", 1: "INCORRECT"}, label2id={"CORRECT": 0, "INCORRECT": 1}).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(data) // args.batch)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    model.train()
    started, step = time.monotonic(), 0
    for epoch in range(args.epochs):
        for at in range(0, len(data) - args.batch + 1, args.batch):
            if step % 200 == 0:
                while site_busy():
                    print("a visitor is in the space; pausing", flush=True)
                    time.sleep(30)
            batch = data[at: at + args.batch]
            inputs = tokenizer([w for w, _ in batch], is_split_into_words=True, return_tensors="pt",
                               padding=True, truncation=True, max_length=64)
            labels = torch.full(inputs.input_ids.shape, -100)
            for row, (_, word_labels) in enumerate(batch):
                previous = None
                for k, w in enumerate(inputs.word_ids(row)):
                    if w is not None and w != previous:
                        labels[row, k] = word_labels[w]
                    previous = w
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels.to("cuda")).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.monotonic() - started:.0f}s", flush=True)
    # ELECTRA-large fine-tuning sometimes collapses to predicting the base rate for every word;
    # such a model must not be saved as if it had trained.
    model.eval()
    pairs = {"do_agreement": ("she don't like rain", "she doesn't like rain"),
             "did_past": ("did you saw the film", "did you see the film"),
             "double_comparative": ("this one is more better", "this one is better")}
    wrong, right = next(pair for name, pair in pairs.items() if name not in exclude)
    probe = [wrong.split(), right.split()]
    inputs = tokenizer(probe, is_split_into_words=True, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        p = torch.softmax(model(**inputs).logits.float(), -1)[..., 1].max(-1).values.tolist()
    print(f"sanity: P(incorrect) {p[0]:.3f} on an error, {p[1]:.3f} on its correction", flush=True)
    if p[0] - p[1] < 0.5:
        raise SystemExit("training collapsed; not saving (try another --seed or a lower --lr)")
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    json.dump({"base": args.base, "lr": args.lr, "seed": args.seed, "exclude": sorted(exclude), "sentences": args.sentences, "prefixes": len(data)},
              open(os.path.join(args.out, "training.json"), "w"))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
