"""Deterministic grammar-error injection with exact labels (ADR-041).

Every injector is a pure function `words -> Injection | None`. It only makes errors that are
*prefix-decidable*: once the word at `decidable_at` has been heard, no continuation makes the
sentence grammatical again ("she don't…", "did you saw…", "can goes…"). Those are the errors a
streaming monitor can flag with high precision before the visitor finishes; errors that a
continuation could still repair ("two book" → "two book clubs") are deliberately not made.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

IRREGULAR = {  # base: (past, participle)
    "be": ("was", "been"), "begin": ("began", "begun"), "break": ("broke", "broken"), "bring": ("brought", "brought"),
    "build": ("built", "built"), "buy": ("bought", "bought"), "choose": ("chose", "chosen"), "come": ("came", "come"),
    "do": ("did", "done"), "draw": ("drew", "drawn"), "drink": ("drank", "drunk"), "drive": ("drove", "driven"),
    "eat": ("ate", "eaten"), "fall": ("fell", "fallen"), "feel": ("felt", "felt"), "find": ("found", "found"),
    "fly": ("flew", "flown"), "forget": ("forgot", "forgotten"), "get": ("got", "gotten"), "give": ("gave", "given"),
    "go": ("went", "gone"), "grow": ("grew", "grown"), "have": ("had", "had"), "hear": ("heard", "heard"),
    "know": ("knew", "known"), "leave": ("left", "left"), "make": ("made", "made"), "meet": ("met", "met"),
    "pay": ("paid", "paid"), "read": ("read", "read"), "ride": ("rode", "ridden"), "run": ("ran", "run"),
    "say": ("said", "said"), "see": ("saw", "seen"), "sell": ("sold", "sold"), "send": ("sent", "sent"),
    "sing": ("sang", "sung"), "sit": ("sat", "sat"), "speak": ("spoke", "spoken"), "spend": ("spent", "spent"),
    "stand": ("stood", "stood"), "swim": ("swam", "swum"), "take": ("took", "taken"), "teach": ("taught", "taught"),
    "tell": ("told", "told"), "think": ("thought", "thought"), "throw": ("threw", "thrown"), "understand": ("understood", "understood"),
    "wear": ("wore", "worn"), "win": ("won", "won"), "write": ("wrote", "written"),
}
PAST = {past: base for base, (past, _) in IRREGULAR.items()}
PARTICIPLE = {part: base for base, (_, part) in IRREGULAR.items()}
# Distinct past and participle forms, so swapping one for the other is an unambiguous error.
# "get" is left out: "have got" is standard British English, so "have gotten" -> "have got" is no error.
DISTINCT = {base for base, (past, part) in IRREGULAR.items() if past != part and base not in ("read", "get")}
# Words that may stand between an auxiliary and its participle ("have never seen").
BETWEEN = {"not", "never", "already", "ever", "just", "also", "always", "really", "finally", "recently"}
THIRD = {"he", "she", "it"}
PLURAL = {"i", "you", "we", "they"}
# Verbs whose base and past are spelled alike ("did you read"), so a swap is no error at all.
SAME_SPELLING = {"read"}
MODALS = {"can", "could", "should", "will", "would", "must", "might"}
COMPARATIVE = {"better", "faster", "bigger", "smaller", "easier", "harder", "cheaper", "simpler", "stronger", "smarter", "older", "newer"}
VOWEL_SOUND = re.compile(r"^(?:[aeio]|u(?!ni|se|su|ro|te)|hour|honest)", re.I)


@dataclass(frozen=True)
class Injection:
    words: list[str]
    start: int          # first erroneous word
    end: int            # one past the last erroneous word
    decidable_at: int   # index of the word after which the prefix is certainly wrong
    category: str
    trigger: int        # the word that makes [start, end) wrong ("she" in "she don't"); <= start

    @property
    def context(self) -> range:
        """Every word the error depends on: if the recognizer loses any of them, the error is gone."""
        return range(min(self.trigger, self.start), self.end)


def bare(word: str) -> str:
    return re.sub(r"[^\w']", "", word).lower()


def keep_case(original: str, new: str) -> str:
    core = re.sub(r"[^\w']", "", original)
    out = new.capitalize() if core[:1].isupper() else new
    return original.replace(core, out, 1) if core else out


def third_person(base: str) -> str:
    if base in ("have",):
        return "has"
    if base in ("do", "go"):
        return base + "es"
    if re.search(r"(s|sh|ch|x|z)$", base):
        return base + "es"
    if re.search(r"[^aeiou]y$", base):
        return base[:-1] + "ies"
    return base + "s"


def do_agreement(words: list[str], rng: random.Random) -> Injection | None:
    swap = {"doesn't": "don't", "does": "do", "don't": "doesn't", "do": "does"}
    for i in range(len(words) - 1):
        subject, verb = bare(words[i]), bare(words[i + 1])
        if verb in ("doesn't", "does") and subject in THIRD or verb in ("don't", "do") and subject in PLURAL:
            new = words[:]
            new[i + 1] = keep_case(words[i + 1], swap[verb])
            return Injection(new, i + 1, i + 2, i + 1, "do_agreement", i)
    for i in range(len(words) - 1):  # questions: "Does she…" -> "Do she…"
        aux, subject = bare(words[i]), bare(words[i + 1])
        if aux == "does" and subject in THIRD or aux == "do" and subject in {"they", "you", "we"}:
            new = words[:]
            new[i] = keep_case(words[i], swap[aux])
            return Injection(new, i, i + 2, i + 1, "do_agreement", i)
    return None


def be_agreement(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 1):
        subject, verb = bare(words[i]), bare(words[i + 1])
        wrong = None
        if subject in THIRD and verb == "is":
            wrong = "are"
        elif subject in ("they", "we", "you") and verb == "are":
            wrong = "is"
        elif subject == "i" and verb == "am":
            wrong = rng.choice(["is", "are"])
        if wrong:
            new = words[:]
            new[i + 1] = keep_case(words[i + 1], wrong)
            return Injection(new, i + 1, i + 2, i + 1, "be_agreement", i)
    return None


def modal_form(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 2):
        if bare(words[i]) in MODALS:
            # "can you go" or "can go": the verb is one or two words on.
            for j in (i + 1, i + 2):
                base = bare(words[j])
                # A capitalized word inside the sentence is a name ("Go", the language), not a verb.
                if base in IRREGULAR and base not in {"be", "have", "do"} | SAME_SPELLING and not words[j][:1].isupper():
                    new = words[:]
                    new[j] = keep_case(words[j], rng.choice([IRREGULAR[base][0], third_person(base)]))
                    return Injection(new, j, j + 1, j, "modal_form", i)
    return None


def did_past(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 2):
        if bare(words[i]) in ("did", "didn't"):
            for j in (i + 1, i + 2):
                base = bare(words[j])
                if base in IRREGULAR and base not in {"be", "do"} | SAME_SPELLING:
                    new = words[:]
                    new[j] = keep_case(words[j], IRREGULAR[base][0])
                    return Injection(new, j, j + 1, j, "did_past", i)
    return None


def perfect_form(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 1):
        if bare(words[i]) in ("have", "has", "haven't", "hasn't", "i've", "you've", "we've", "they've", "she's", "he's"):
            # The participle follows directly, or after one adverb ("have never seen"); never
            # further, so "have to come" is not read as a perfect.
            for j in (i + 1, i + 2):
                if j >= len(words) or j == i + 2 and bare(words[i + 1]) not in BETWEEN:
                    break
                part = bare(words[j])
                base = PARTICIPLE.get(part)
                if base in DISTINCT:
                    new = words[:]
                    new[j] = keep_case(words[j], IRREGULAR[base][0])
                    return Injection(new, j, j + 1, j, "perfect_form", i)
    return None


def third_person_verb(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 1):
        if bare(words[i]) in THIRD and i + 1 < len(words):
            verb = bare(words[i + 1])
            base = next((b for b in IRREGULAR if third_person(b) == verb), None)
            # "like" is also a spoken filler ("she, like, …"), so it is never the injected verb.
            if base and base not in {"be", "have", "do"} | SAME_SPELLING:
                new = words[:]
                new[i + 1] = keep_case(words[i + 1], base)
                return Injection(new, i + 1, i + 2, i + 1, "third_person", i)
    return None


def article(words: list[str], rng: random.Random) -> Injection | None:
    for i in range(len(words) - 1):
        art, noun = bare(words[i]), bare(words[i + 1])
        if art == "an" and VOWEL_SOUND.match(noun):
            new = words[:]
            new[i] = keep_case(words[i], "a")
            return Injection(new, i, i + 2, i + 1, "article", i)
        if art == "a" and noun and not VOWEL_SOUND.match(noun) and noun[0] not in "hu":
            new = words[:]
            new[i] = keep_case(words[i], "an")
            return Injection(new, i, i + 2, i + 1, "article", i)
    return None


def double_comparative(words: list[str], rng: random.Random) -> Injection | None:
    for i, word in enumerate(words):
        if bare(word) in COMPARATIVE and (i == 0 or bare(words[i - 1]) not in ("more", "much", "even", "far", "a", "lot")):
            new = words[:i] + ["more"] + words[i:]
            return Injection(new, i, i + 2, i + 1, "double_comparative", i)
    return None


INJECTORS: dict[str, Callable[[list[str], random.Random], Injection | None]] = {
    "do_agreement": do_agreement, "be_agreement": be_agreement, "modal_form": modal_form, "did_past": did_past,
    "perfect_form": perfect_form, "third_person": third_person_verb, "article": article,
    "double_comparative": double_comparative,
}


def inject(text: str, rng: random.Random, only: str | None = None) -> Injection | None:
    """One error, from a random applicable injector (or the named one)."""
    words = text.split()
    names = [only] if only else rng.sample(list(INJECTORS), len(INJECTORS))
    for name in names:
        if (made := INJECTORS[name](words, rng)) is not None:
            return made
    return None
