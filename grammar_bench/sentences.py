"""Correct visitor utterances for the grammar-verifier corpus (ADR-041), written by the local
Qwen3-4B-Instruct-2507 (Apache-2.0) so nothing here comes from a licensed learner corpus.

Each request asks for short spoken lines a visitor might say to the digital human of an AI
engineer, steered towards the structures the error injectors need (pronoun subjects, do/does,
did, modals, perfect tenses, a/an, comparatives). Output: one JSON line per sentence.

    .venv/bin/python -m grammar_bench.sentences --out grammar_bench/data/sentences.jsonl --rounds 120
"""
from __future__ import annotations

import argparse
import json
import random
import re

TOPICS = [
    "the mirror and the drawn world on the site", "how the digital human was built", "machine learning work",
    "voice cloning and speech", "career and past jobs", "hobbies and weekends", "programming languages",
    "the GPU and hardware", "travel and cities", "music and films", "learning and school", "food and cooking",
    "the weather and small talk", "startups and products", "robots and the future", "books and reading",
]
STRUCTURES = [
    "questions that start with 'Does he', 'Does she' or 'Does it'", "sentences with 'she doesn't' or 'he doesn't'",
    "questions that start with 'Did you'", "sentences with 'can', 'could', 'should' or 'will' followed by a verb",
    "sentences with 'have' or 'has' followed by a past participle like seen, gone, written, built",
    "sentences that use 'a' or 'an' before a noun", "sentences with 'he', 'she' or 'it' followed by a present-tense verb",
    "sentences with 'they are', 'he is' or 'I am'", "sentences with a comparative like better, faster, bigger",
    "questions that start with 'Do you' or 'Do they'",
]
PROMPT = (
    "Write {n} different things a visitor might say out loud to the digital human of an AI engineer, about {topic}. "
    "Use mostly {structure}. Each line is one natural spoken sentence of 6 to 16 words, grammatically correct, "
    "plain words, no names, no numbers written as digits, no quotes. Output only the lines, one per line."
)


def lines(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", raw).strip().strip('"')
        words = line.split()
        if 6 <= len(words) <= 18 and not re.search(r"\d", line) and line[-1:] in ".?!":
            out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    path = snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="cuda", dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    seen: set[str] = set()
    with open(args.out, "w") as out:
        for round_ in range(0, args.rounds, args.batch):
            prompts = []
            for _ in range(min(args.batch, args.rounds - round_)):
                prompt = PROMPT.format(n=15, topic=rng.choice(TOPICS), structure=rng.choice(STRUCTURES))
                prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                             tokenize=False, add_generation_prompt=True))
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=500, do_sample=True, temperature=0.9, top_p=0.95)
            for row in generated[:, inputs.input_ids.shape[1]:]:
                for line in lines(tokenizer.decode(row, skip_special_tokens=True)):
                    key = line.lower()
                    if key not in seen:
                        seen.add(key)
                        out.write(json.dumps({"text": line}) + "\n")
            out.flush()
            print(f"{round_ + args.batch}/{args.rounds} rounds, {len(seen)} sentences", flush=True)


if __name__ == "__main__":
    main()
