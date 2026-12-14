"""Grammar correction for the visitor (ADR-042): two checks must agree before the digital human
corrects anyone.

1. The probe: a resident local model (Qwen3-4B in the original system) asked whether the final
   transcript holds a grammar mistake; the score is P(Yes) against P(No). It costs one forward
   pass of some sixty tokens and no memory of its own.
2. The confirmation: only when the probe fires, Claude Haiku is asked for the corrected
   sentence. It is told to ignore what speech and recognition make of a sentence: fillers,
   missing punctuation, false starts, informal or regional usage, and words that look
   misheard. No correction, no remark.

grammar_bench/confirm.py scores this pair on held-out recordings. Nothing the visitor said
is stored; the turn records only whether a correction was made.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Callable


LOG = logging.getLogger("mirror.grammar")
ENABLED = os.environ.get("MIRROR_GRAMMAR", "1") != "0"
# The streaming half (ADR-042): Flink's monitor flags a prefix and the cloud is asked at once.
EARLY = os.environ.get("MIRROR_GRAMMAR_EARLY", "1") != "0"
EARLY_KEEP_S = 30.0
# Chosen on the corpus train+dev rows by grammar_bench/confirm.py.
THRESHOLD = float(os.environ.get("MIRROR_GRAMMAR_THRESHOLD", "0.99"))
MODEL = "claude-haiku-4-5-20251001"
API_URL = "https://api.anthropic.com/v1/messages"
MIN_WORDS = 3
# The same words the benchmark scored (grammar_bench/verifiers.PROBE; a test keeps them equal):
# written for a prefix still being spoken, it reads a finished sentence just as well.
PROBE = (
    "Below is the beginning of something a person is saying out loud, transcribed by speech recognition. "
    "It may stop mid-sentence and has no punctuation. Does the part already said contain a grammar mistake "
    "(agreement, verb form, comparative, article) that no continuation could fix? Answer Yes or No.\n\n\"{text}\""
)
CONFIRM = """You help an English learner who is talking to a voice assistant. Below is what they said, as transcribed by speech recognition: no punctuation, possibly with recognition errors.

Decide whether the speaker made a clear grammar mistake that any careful native speaker would fix: subject-verb agreement, verb tense or form, a wrong or missing article, a wrong comparative or superlative, a wrong preposition, plural or countable nouns, word order.

These are NOT mistakes, never correct them: fillers and false starts (um, like, I mean, you know); missing punctuation or capitals; casual spoken style, contractions and fragments; a tag at the end (I do, right); collective nouns with a plural verb (the team are, the staff are, the group are); "none of them is" and "none of them are"; "data is" and "data are"; two nouns joined by "and" taking a singular verb when they read as one thing; regional usage (reckon, chook, mate); anything a native speaker would say without a second thought. A word that looks like a recognition error of a similar-sounding correct word (mean for main, recognize for reckon, and for in) is not the speaker's mistake. Choosing a different word is not grammar. When in doubt, it is not a mistake.

Reply with JSON only. If there is no clear mistake: {"corrected": null}
Otherwise: {"category": "<agreement | tense | verb form | article | comparative | preposition | plural | word order>", "corrected": "<the whole sentence, corrected, with nothing else changed>", "wrong": "<the wrong words as said>", "right": "<the replacement>"}"""
# Added for a prefix the visitor is still speaking (the streaming monitor's flag).
PARTIAL = ("\n\nThe speaker has not finished: the text may stop mid-sentence. A sentence that is only "
           "unfinished is not a mistake; correct only words already said that no continuation could fix.")
CATEGORIES = {"agreement", "tense", "verb form", "article", "comparative", "preposition", "plural", "word order"}


class Corrector:
    """The cloud half of the check; `check` is what grammar_bench/confirm.py scores."""

    def __init__(self, api_key: str | None = None, budget=None) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        # An optional spend cap with a take(name) -> bool method; benchmarks pass none.
        self.budget = budget

    def ask(self, text: str, partial: bool = False, timeout_s: float = 4.0) -> dict | None:
        """Haiku's raw verdict on `text`, or None when the service failed. `partial`: the text
        is a prefix of an utterance still being spoken."""
        import httpx

        if not self.api_key or (self.budget is not None and not self.budget.take("grammar")):
            return None
        body = {"model": MODEL, "max_tokens": 200, "system": CONFIRM + (PARTIAL if partial else ""),
                "messages": [{"role": "user", "content": text[:500]}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
        for _ in range(2):
            try:
                response = httpx.post(API_URL, json=body, headers=headers, timeout=timeout_s)
                if response.status_code != 200:
                    continue
                reply = "".join(b.get("text", "") for b in response.json()["content"] if b.get("type") == "text")
                start = reply.find("{")
                verdict = json.JSONDecoder().raw_decode(reply[start:])[0] if start >= 0 else None
            except Exception:  # noqa: BLE001
                continue
            if isinstance(verdict, dict):
                return verdict
        return None

    def check(self, text: str, partial: bool = False) -> dict | None:
        """The correction of `text` that survives `clean`, or {"corrected": None}; None on failure."""
        verdict = self.ask(text, partial)
        return None if verdict is None else clean(text, verdict)


def _words(s: str) -> list[str]:
    return re.sub(r"[^a-z' ]", " ", s.lower()).split()


def _contains(text: list[str], part: list[str]) -> bool:
    """`part` appears in `text` as whole words."""
    return bool(part) and f" {' '.join(part)} " in f" {' '.join(text)} "


def clean(text: str, verdict: dict) -> dict:
    """Keep a correction only if it is one: a grammar category, a changed sentence, wrong words
    the visitor really said (as whole words), and right words that are in the correction."""
    corrected, wrong, right = verdict.get("corrected"), verdict.get("wrong"), verdict.get("right")
    if not (isinstance(corrected, str) and isinstance(wrong, str) and isinstance(right, str)):
        return {"corrected": None}
    said, fixed, bad, good = _words(text), _words(corrected), _words(wrong), _words(right)
    if (verdict.get("category") not in CATEGORIES or fixed == said or bad == good
            or not _contains(said, bad) or not _contains(fixed, good)):
        return {"corrected": None}
    return {"corrected": corrected.strip(), "wrong": wrong.strip(), "right": right.strip(),
            "category": verdict["category"]}


_corrector = Corrector()
_pool = None
# A check queued behind slow cloud calls for longer than this is no use to its turn.
STALE_S = 3.0


class Check:
    """One utterance's check in flight. `result` is set at once when no cloud call is needed;
    otherwise `future` brings the outcome. `blocking`: the probe saw a mistake, so the answer's
    first sentence may wait a moment for the correction; without a probe score it never does."""

    def __init__(self, result: dict | None = None, future=None, blocking: bool = False) -> None:
        self.result, self.future, self.blocking = result, future, blocking

    def done(self) -> bool:
        return self.result is not None or (self.future is not None and self.future.done())

    def outcome(self) -> dict:
        if self.result is not None:
            return self.result
        try:
            return self.future.result()
        except Exception:  # noqa: BLE001
            LOG.exception("grammar check failed")
            return {"result": "failed"}


def _probe(text: str, probe: Callable[[str], float | None] | None) -> float | None:
    try:
        return probe(PROBE.format(text=text)) if probe is not None else None
    except Exception:  # noqa: BLE001
        LOG.exception("grammar probe failed")
        return None


def _confirm(text: str, score: float | None, queued: float | None = None) -> dict:
    started = time.monotonic()
    if queued is not None and started - queued > STALE_S:
        return {"result": "stale", "probe": score}
    verdict = _corrector.check(text)
    seconds = round(time.monotonic() - started, 2)
    if verdict is None:
        return {"result": "failed", "probe": score, "check_s": seconds}
    if not verdict.get("corrected"):
        return {"result": "declined", "probe": score, "check_s": seconds}
    return {"result": "confirmed", "probe": score, "verdict": verdict, "check_s": seconds}


def assess(text: str, probe: Callable[[str], float | None] | None = None) -> dict:
    """The whole decision for one finished utterance, synchronously. Results: skipped (off, or
    too short), passed (the probe saw no mistake), confirmed, declined (the cloud saw none),
    failed (the cloud did not answer)."""
    if not ENABLED or len(text.split()) < MIN_WORDS:
        return {"result": "skipped"}
    score = _probe(text, probe)
    if score is not None and score < THRESHOLD:
        return {"result": "passed", "probe": round(score, 4)}
    return _confirm(text, None if score is None else round(score, 4))


def _submit(fn, *args):
    global _pool
    if _pool is None:
        from concurrent.futures import ThreadPoolExecutor
        _pool = ThreadPoolExecutor(4, thread_name_prefix="grammar")
    return _pool.submit(fn, *args)


# The streaming half's state, by session, under one lock (the flag endpoint runs on FastAPI's
# threadpool, a turn on its own thread):
#   _early[session]    = (utterance, when flagged, Future of the prefix's cleaned verdict)
#   _answered[session] = the latest utterance a turn has started for: later flags for it or an
#                        earlier one are of no use to anyone and are not sent to the cloud
#   _scored[session]   = (utterance, final transcript, the probe's score of it), from the
#                        producer, so a turn whose probe finds the model busy can still use it
# "utterance" here is the producer's key, unique per conversation link (StreamLink.key).
_lock = threading.Lock()
_early: dict[str, tuple[int, float, object]] = {}
_answered: dict[str, int] = {}
_scored: dict[str, tuple[int, str, float]] = {}


def _forget_old(now: float) -> None:
    for key in [k for k, v in list(_early.items()) if now - v[1] > EARLY_KEEP_S]:
        _early.pop(key, None)


def flagged(session: str, utterance: int, prefix: str,
            on_verdict: Callable[[dict], None] | None = None) -> None:
    """Flink's monitor flagged a prefix of an utterance still being spoken: ask the cloud now.
    One per utterance; never for an utterance a turn has already started for. `on_verdict` is
    called (on a worker thread) with a confirmed correction: the eager mode cuts in with it."""
    if not (ENABLED and EARLY) or len(prefix.split()) < MIN_WORDS:
        return
    now = time.monotonic()
    with _lock:
        _forget_old(now)
        held = _early.get(session)
        if (held and held[0] == utterance) or utterance <= _answered.get(session, -1):
            return
        _early[session] = (utterance, now, None)
    future = _submit(_corrector.check, prefix, True)
    with _lock:
        if _early.get(session, (None,))[0] == utterance:
            _early[session] = (utterance, now, future)
    if on_verdict is not None:
        def done(f) -> None:
            try:
                verdict = f.result()
            except Exception:  # noqa: BLE001
                return
            if verdict and verdict.get("corrected"):
                on_verdict(verdict)
        future.add_done_callback(done)


def forget(session: str) -> None:
    """The conversation link closed: drop everything kept for the session, its last final
    transcript included."""
    with _lock:
        for state in (_early, _answered, _scored):
            state.pop(session, None)


def scored(session: str, utterance: int, text: str, score: float) -> None:
    """The producer's probe score of an utterance's final transcript."""
    with _lock:
        _scored[session] = (utterance, text, score)


def _turn_state(session: str | None, utterance: int | None, text: str) -> tuple[float | None, dict | None]:
    """For a turn that is starting: the producer's score of exactly these words, if it has one,
    and a ready early correction for this utterance whose wrong words are still in them. The
    session's early entry is used up either way."""
    if not session:
        return None, None
    with _lock:
        held = _early.pop(session, None)
        known = _scored.get(session)
        if utterance is not None:
            _answered[session] = max(utterance, _answered.get(session, -1))
    score = known[2] if known and known[0] == utterance and known[1] == text else None
    if (utterance is None or not held or held[0] != utterance or held[2] is None or not held[2].done()
            or time.monotonic() - held[1] > EARLY_KEEP_S):
        return score, None
    try:
        verdict = held[2].result()
    except Exception:  # noqa: BLE001
        return score, None
    if not verdict or not verdict.get("corrected") or not _contains(_words(text), _words(verdict["wrong"])):
        return score, None
    return score, verdict


def start(text: str, probe: Callable[[str], float | None] | None = None, session: str | None = None,
          utterance: int | None = None) -> Check:
    """`assess` for a turn: the probe now (one pass, it never waits for the model's lock; the
    producer's score of the same words stands in when the model is busy), the cloud on a worker
    thread only when needed. A correction the streaming path found early for this utterance is
    used, without a second cloud call, only when the probe also flags the final transcript."""
    known, early = _turn_state(session, utterance, text)
    if not ENABLED or len(text.split()) < MIN_WORDS:
        return Check({"result": "skipped"})
    score = _probe(text, probe)
    if score is None:
        score = known
    if score is not None and score < THRESHOLD:
        return Check({"result": "passed", "probe": round(score, 4)})
    rounded = None if score is None else round(score, 4)
    if score is not None and early:
        return Check({"result": "confirmed", "probe": rounded, "verdict": early, "early": True})
    return Check(future=_submit(_confirm, text, rounded, time.monotonic()), blocking=score is not None)


# The local model, asked to answer, sometimes corrects the learner itself (“I go”, not “I go to”)
# and gets it wrong, contradicting the checked remark or "fixing" a correct sentence. Only
# remark() may correct; a reply sentence shaped like a correction is dropped (local modes).
SELF_CORRECTION = re.compile(
    r"[“\"][^”\"]{1,60}[”\"][,;:]?\s*(?:[—–-]\s*)?(?:and\s+)?not\s+(?:[“\"]|the\s|a\s|with\s)"
    r"|\bnot\s+[“\"][^”\"]{1,60}[”\"]|\bshould\s+be\s+[“\"]",
    re.IGNORECASE,
)


REMARK_LEAD = "Quick tip, if I heard you right:"


def self_correction(sentence: str) -> bool:
    return not sentence.lstrip().startswith(REMARK_LEAD) and bool(SELF_CORRECTION.search(sentence))


def remark(verdict: dict) -> str:
    """What the digital human says about the visitor's English: short, kind, and hedged on the hearing."""
    return f"{REMARK_LEAD} “{verdict['right']}”, not “{verdict['wrong']}”."
