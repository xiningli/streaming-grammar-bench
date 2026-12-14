"""Depth pruning of the grammar probe.

The probe is Qwen3-4B-Instruct-2507 asked one Yes/No question per prefix (verifiers.GrammarProbe).
Pruning removes whole decoder layers: the ones that change the hidden state least, by block
influence (Men et al., ShortGPT, 2024): BI = 1 - cos(input, output) of a layer, averaged over
tokens. Influence is measured once on calibration prompts built from Tatoeba sentences with
injected errors (train_detector's data, never the benchmark's), so the benchmark stays held out.

A pruned probe is a verifier named probe-p<k> (k layers removed) and is scored like any other:
thresholds are refit on the corpus's train and dev splits, so a shifted P(Yes) is not penalised.

    .venv/bin/python -m grammar_bench.prune order          # block influence, once
    .venv/bin/python -m grammar_bench.prune latency        # ms per prefix and weight memory, per depth
    .venv/bin/python -m grammar_bench.evaluate --verifiers probe probe-p4 probe-p8 ...
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time

from grammar_bench.paths import RESULTS, WORK
from grammar_bench.verifiers import PROBE, GrammarProbe

ORDER = RESULTS / "prune-order.json"  # committed: the layer ranking used in the paper
DEPTHS = (0, 4, 8, 12, 16)


def calibration(n: int = 256, seed: int = 0) -> list[str]:
    from grammar_bench.train_detector import examples, sentences

    rng = random.Random(seed)
    rows = examples(sentences(n, rng, set()), rng, set())
    return [PROBE.format(text=" ".join(words)) for words, _ in rows[:n]]


def drop_layers(model, drop: list[int]) -> None:
    """Remove decoder layers in place and renumber the rest, so the cache and masks agree."""
    import torch

    inner = model.model
    keep = [i for i in range(len(inner.layers)) if i not in set(drop)]
    inner.layers = torch.nn.ModuleList(inner.layers[i] for i in keep)
    for new, layer in enumerate(inner.layers):
        layer.self_attn.layer_idx = new
    model.config.num_hidden_layers = len(keep)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [model.config.layer_types[i] for i in keep]


def block_influence(probe: GrammarProbe, prompts: list[str]) -> list[float]:
    import torch

    total, count = None, 0
    for at in range(0, len(prompts), 16):
        batch = [probe.tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                     add_generation_prompt=True) for p in prompts[at: at + 16]]
        inputs = probe.tokenizer(batch, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            states = probe.model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        mask = inputs["attention_mask"].bool()
        bi = []
        for a, b in zip(states[:-1], states[1:]):
            cos = torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)[mask]
            bi.append((1 - cos).sum().item())
        total = bi if total is None else [x + y for x, y in zip(total, bi)]
        count += int(mask.sum())
    return [x / count for x in total]


def order() -> dict:
    if ORDER.exists():
        return json.loads(ORDER.read_text())
    probe = GrammarProbe()
    bi = block_influence(probe, calibration())
    # The last layer feeds the head directly and the first embeds: ShortGPT keeps neither by rank alone,
    # and neither is ever among the least influential here; the ranking decides.
    result = {"bi": bi, "order": sorted(range(len(bi)), key=lambda i: bi[i]), "calibration": 256}
    ORDER.parent.mkdir(parents=True, exist_ok=True)
    ORDER.write_text(json.dumps(result, indent=1))
    return result


class PrunedProbe(GrammarProbe):
    """k layers removed; healed with the LoRA adapter heal.py trained for this k: "h" distilled
    on P(Yes) (KL), "m" on the Yes-No logit margin."""

    def __init__(self, k: int, healed: str = "") -> None:
        super().__init__()
        self.name = f"probe-p{k}{healed}"
        if k:
            drop_layers(self.model, order()["order"][:k])
        if healed:
            from peft import PeftModel

            from grammar_bench.heal import adapter_dir
            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir(k, healed))).eval()


def parse(name: str) -> tuple[int, str]:
    """probe-p12 -> (12, ""); probe-p12h -> (12, "h"); probe-p12m -> (12, "m")."""
    rest = name[len("probe-p"):]
    k = rest.rstrip("hm")
    return int(k), rest[len(k):]


def latency(depths=DEPTHS, runs: int = 60) -> dict:
    """Milliseconds for one prefix (batch 1, a typical 12-word prefix), and weight memory."""
    import torch

    prompt = PROBE.format(text="yesterday my brother and me goes to the market to buy some")
    out = {}
    probe = GrammarProbe()
    full = list(range(len(probe.model.model.layers)))
    ranked = order()["order"]
    removed: list[int] = []
    for k in sorted(depths):
        # Remove more layers from the same loaded model: indices refer to the original numbering.
        extra = [i for i in ranked[:k] if i not in removed]
        current = [i for i in full if i not in removed]
        drop_layers(probe.model, [current.index(i) for i in extra])
        removed += extra
        text = probe.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                   add_generation_prompt=True)
        inputs = probe.tokenizer([text], return_tensors="pt").to("cuda")
        times = []
        for i in range(runs + 5):
            torch.cuda.synchronize()
            began = time.perf_counter()
            with torch.inference_mode():
                probe.model(**inputs, logits_to_keep=1, use_cache=False)
            torch.cuda.synchronize()
            if i >= 5:
                times.append((time.perf_counter() - began) * 1000)
        weights = sum(p.numel() * p.element_size() for p in probe.model.parameters()) / 2**20
        out[f"probe-p{k}"] = {"layers": len(probe.model.model.layers), "ms_median": round(statistics.median(times), 2),
                              "ms_p90": round(sorted(times)[int(0.9 * len(times))], 2), "weights_mib": round(weights)}
        print(f"probe-p{k}: {out[f'probe-p{k}']}", flush=True)
    del probe
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # Healed: the same pruned model with its LoRA adapter applied unmerged (as evaluated).
    for k in sorted(depths):
        try:
            healed = PrunedProbe(k, "m")
        except (OSError, ValueError):
            continue
        out[f"probe-p{k}m"] = {"layers": k and 36 - k, **timed(healed, prompt, runs)}
        print(f"probe-p{k}m: {out[f'probe-p{k}m']}", flush=True)
        del healed
        gc.collect()
        torch.cuda.empty_cache()
    return out


def timed(probe, prompt: str, runs: int) -> dict:
    import torch

    text = probe.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True)
    inputs = probe.tokenizer([text], return_tensors="pt").to("cuda")
    times = []
    for i in range(runs + 5):
        torch.cuda.synchronize()
        began = time.perf_counter()
        with torch.inference_mode():
            probe.model(**inputs, logits_to_keep=1, use_cache=False)
        torch.cuda.synchronize()
        if i >= 5:
            times.append((time.perf_counter() - began) * 1000)
    weights = sum(p.numel() * p.element_size() for p in probe.model.parameters()) / 2**20
    return {"ms_median": round(statistics.median(times), 2), "ms_p90": round(sorted(times)[int(0.9 * len(times))], 2),
            "weights_mib": round(weights)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["order", "latency"])
    args = parser.parse_args()
    if args.what == "order":
        result = order()
        print("least influential first:", result["order"][:16])
    else:
        from grammar_bench.paths import RESULTS
        (RESULTS / "prune-latency.json").write_text(json.dumps(latency(), indent=1))


if __name__ == "__main__":
    main()
