"""Streaming verifiers: high-precision, low-recall checks over a growing transcript.

The shape, in two vocabularies:

- *Functional.* A verifier is a pure function from a transcript prefix to a score in [0, 1]
  ("how sure am I that what has been said so far is already wrong"). A monitor is a fold over
  the stream of prefixes that turns scores into at most one verdict; it latches, so a verdict
  once given is never taken back. Verifiers compose: `both` (min: fires only when every member
  is sure, raising precision) and `either` (max: raising recall).
- *Object-oriented.* `Verifier` is the interface; grammar is its first two implementations, and
  topic drift or fact checks are further ones that plug into the same monitor.

Mathematically the target is a safety property: a prefix that no continuation can repair is a
*bad prefix*, and a sound monitor fires only on bad prefixes. Precision comes from that design
(score the stable prefix, demand a high threshold held over consecutive prefixes); recall is
whatever is decidable before the visitor stops.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol, Sequence


class Verifier(Protocol):
    name: str

    def score(self, prefixes: Sequence[str]) -> list[float]:
        """Batched: one score per prefix, each judged on its own (no hidden state)."""


@dataclass(frozen=True)
class Combined:
    name: str
    members: tuple[Verifier, ...]
    join: Callable[[Iterable[float]], float]

    def score(self, prefixes: Sequence[str]) -> list[float]:
        columns = [m.score(prefixes) for m in self.members]
        return [self.join(row) for row in zip(*columns)]


def both(*members: Verifier) -> Combined:
    return Combined("+".join(m.name for m in members), members, min)


def either(*members: Verifier) -> Combined:
    return Combined("|".join(m.name for m in members), members, max)


def stable(text: str, final: bool) -> str:
    """The part of a partial transcript worth judging: its last word may still change."""
    return text if final else text.rsplit(" ", 1)[0] if " " in text else ""


@dataclass(frozen=True)
class Policy:
    threshold: float
    consecutive: int = 1   # prefixes in a row at or above the threshold before firing


def monitor(scores: Sequence[float], policy: Policy) -> int | None:
    """Fold over one utterance's prefix scores: the index of the prefix it fires on, or None.
    It latches: the first firing is the verdict, whatever follows."""
    run = 0
    for index, score in enumerate(scores):
        run = run + 1 if score >= policy.threshold else 0
        if run >= policy.consecutive:
            return index
    return None


# ---- grammar ----------------------------------------------------------------------------------

PROBE = (
    "Below is the beginning of something a person is saying out loud, transcribed by speech recognition. "
    "It may stop mid-sentence and has no punctuation. Does the part already said contain a grammar mistake "
    "(agreement, verb form, comparative, article) that no continuation could fix? Answer Yes or No.\n\n\"{text}\""
)


class GrammarProbe:
    """Qwen3-4B-Instruct-2507, asked zero-shot; score = P(Yes) against P(No)."""

    name = "probe"

    def __init__(self, model=None, tokenizer=None) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        path = snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = model or AutoModelForCausalLM.from_pretrained(
            path, device_map="cuda", dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        self.yes = self.tokenizer.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tokenizer.encode("No", add_special_tokens=False)[0]

    def score(self, prefixes: Sequence[str]) -> list[float]:
        import torch

        out: list[float] = []
        for at in range(0, len(prefixes), 32):
            batch = prefixes[at: at + 32]
            prompts = [self.tokenizer.apply_chat_template(
                [{"role": "user", "content": PROBE.format(text=p)}], tokenize=False, add_generation_prompt=True)
                for p in batch]
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, [self.yes, self.no]].float()
            if getattr(self, "logit", False):  # logit(Yes) - logit(No): no saturation near P = 1
                probs = (logits[:, 0] - logits[:, 1]).tolist()
                empty = -100.0
            else:
                probs = torch.softmax(logits, -1)[:, 0].tolist()
                empty = 0.0
            out.extend(empty if not p.strip() else s for p, s in zip(batch, probs))
        return out


class GrammarDetector:
    """A token-level grammatical error detector (ELECTRA); score = the highest per-word P(incorrect).
    The default checkpoint is gotutiyan/token-ged-electra-large-bin, CC-BY-NC-SA, research use
    only: a local benchmark, never served."""

    name = "ged"

    def __init__(self, checkpoint: str = "gotutiyan/token-ged-electra-large-bin") -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForTokenClassification.from_pretrained(checkpoint, dtype=torch.float16).to("cuda").eval()

    def score(self, prefixes: Sequence[str]) -> list[float]:
        import torch

        out: list[float] = []
        for at in range(0, len(prefixes), 64):
            batch = [p.split() or ["."] for p in prefixes[at: at + 64]]
            inputs = self.tokenizer(batch, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True).to("cuda")
            with torch.inference_mode():
                probs = torch.softmax(self.model(**inputs).logits.float(), -1)[..., 1]
            for row, words in enumerate(batch):
                ids = inputs.word_ids(row)
                word_p = [probs[row, k].item() for k, w in enumerate(ids) if w is not None]
                out.append(max(word_p) if prefixes[at + row].strip() and word_p else 0.0)
        return out
