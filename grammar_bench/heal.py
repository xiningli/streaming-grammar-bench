"""Heal a depth-pruned probe by distillation.

The pruned probe (prune.PrunedProbe, k layers removed) gets a LoRA adapter trained to give the
same P(Yes) as the full probe on Tatoeba prefixes with injected errors: train_detector's data,
never the benchmark's sentences. No labels are used: the teacher's soft answer is the target
(KL between the two-way Yes/No distributions), so healing recovers what pruning lost and adds no
supervision the full probe did not have.

Two targets (--loss):
  kl      the two-way P(Yes)/P(No) distribution (adapter heal-p{k}, name probe-p{k}h);
  margin  the Yes-No logit margin, squared error (adapter heal-p{k}m, name probe-p{k}m).
The deployed threshold sits where P(Yes) is within 1e-7 of 1, a region KL barely sees; the
margin keeps the teacher's ranking out there.

    .venv/bin/python -m grammar_bench.heal --k 12      # work/prune/heal-p12
    .venv/bin/python -m grammar_bench.evaluate --verifiers probe-p12h
"""
from __future__ import annotations

import argparse
import json
import random
import time

from grammar_bench.paths import WORK
from grammar_bench.verifiers import PROBE

TEACHER = WORK / "prune" / "teacher.json"
MARGINS = WORK / "prune" / "teacher-margin.json"
CLAMP = 30.0


def adapter_dir(k: int, variant: str = "h"):
    return WORK / "prune" / (f"heal-p{k}" if variant == "h" else f"heal-p{k}{variant}")


def teacher_margins(texts: list[str]) -> dict[str, float]:
    """The full probe's logit(Yes) - logit(No) for each prefix (cached)."""
    cache = json.loads(MARGINS.read_text()) if MARGINS.exists() else {}
    todo = [t for t in texts if t not in cache]
    if todo:
        import torch

        from grammar_bench.verifiers import GrammarProbe
        probe = GrammarProbe()
        tok = probe.tokenizer
        for at in range(0, len(todo), 32):
            batch = todo[at: at + 32]
            prompts = [tok.apply_chat_template([{"role": "user", "content": PROBE.format(text=t)}], tokenize=False,
                                               add_generation_prompt=True) for t in batch]
            inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                logits = probe.model(**inputs, logits_to_keep=1).logits[:, -1, [probe.yes, probe.no]].float()
            cache.update(zip(batch, (logits[:, 0] - logits[:, 1]).tolist()))
            if at % 2048 == 0:
                print(f"  margin {at + len(batch)}/{len(todo)}", flush=True)
        MARGINS.parent.mkdir(parents=True, exist_ok=True)
        MARGINS.write_text(json.dumps(cache))
        del probe
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return {t: cache[t] for t in texts}


def prefixes(n: int, seed: int = 1) -> list[str]:
    from grammar_bench.train_detector import examples, sentences

    rng = random.Random(seed)
    rows = examples(sentences(n, rng, set()), rng, set())
    seen, out = set(), []
    for words, _ in rows:
        text = " ".join(words)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def teacher(texts: list[str]) -> dict[str, float]:
    cache = json.loads(TEACHER.read_text()) if TEACHER.exists() else {}
    todo = [t for t in texts if t not in cache]
    if todo:
        from grammar_bench.verifiers import GrammarProbe
        probe = GrammarProbe()
        for at in range(0, len(todo), 512):
            batch = todo[at: at + 512]
            cache.update(zip(batch, probe.score(batch)))
            print(f"  teacher {at + len(batch)}/{len(todo)}", flush=True)
        TEACHER.parent.mkdir(parents=True, exist_ok=True)
        TEACHER.write_text(json.dumps(cache))
        del probe
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
    return {t: cache[t] for t in texts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--sentences", type=int, default=12000)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--loss", choices=("kl", "margin"), default="kl")
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    from grammar_bench.prune import PrunedProbe

    texts = prefixes(args.sentences)
    target = teacher(texts)
    print(f"{len(texts)} prefixes; teacher P(Yes) >= 0.5 on {sum(v >= 0.5 for v in target.values())}", flush=True)
    margin = teacher_margins(texts) if args.loss == "margin" else {}

    probe = PrunedProbe(args.k)
    model = prepare_model_for_kbit_training(probe.model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.config.use_cache = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / args.steps))
    rng = random.Random(0)
    tok = probe.tokenizer
    began, losses = time.time(), []
    model.train()
    for step in range(args.steps):
        batch = rng.sample(texts, args.batch)
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROBE.format(text=t)}], tokenize=False,
                                           add_generation_prompt=True) for t in batch]
        inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, [probe.yes, probe.no]].float()
        if args.loss == "margin":
            m = torch.tensor([margin[t] for t in batch], device="cuda").clamp(-CLAMP, CLAMP)
            loss = torch.nn.functional.mse_loss(logits[:, 0] - logits[:, 1], m)
        else:
            p = torch.tensor([[target[t], 1 - target[t]] for t in batch], device="cuda").clamp(1e-6, 1)
            loss = torch.nn.functional.kl_div(torch.log_softmax(logits, -1), p, reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        if step % 100 == 0 or step == args.steps - 1:
            print(f"step {step} {args.loss} {sum(losses[-100:]) / len(losses[-100:]):.4f} ({time.time() - began:.0f}s)", flush=True)
    out = adapter_dir(args.k, "h" if args.loss == "kl" else "m")
    model.save_pretrained(out)
    (out / "train.json").write_text(json.dumps({**vars(args), "prefixes": len(texts), "final_loss": sum(losses[-100:]) / 100,
                                                "seconds": round(time.time() - began)}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
