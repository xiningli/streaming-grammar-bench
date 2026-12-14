"""Ask before correcting: a recognition-confidence gate in front of the grammar corrector.

A grammar corrector reads a transcript, so a word the recognizer got wrong becomes a "mistake"
the learner never made: in the confirmation prompt's tuning half, 23 of 27 remaining false
alarms were sentences the recognizer had garbled. The gate uses the recognizer's own word
confidence (NeMo's entropy measure, recorded by confidence.py). When the words a correction is
about were heard with low confidence, the tutor does not correct; it asks "Did you say X?".

    utterance gate  the lowest confidence of any word in the final transcript;
    targeted gate   the lowest confidence of the words the correction calls wrong (the
                    cloud check names them), so a sure correction next to an unsure name passes.

The threshold is fitted on SpeechOcean762's train split only (word level: a word below it is
misrecognized, best F1) and reported on its test split and on this benchmark's three sets.

    .venv/bin/python -m grammar_bench.gate          # writes results/gate.json
"""
from __future__ import annotations

import json
from pathlib import Path
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from grammar_bench import paths

SO = paths.DATA  # speechocean-{train,test}.jsonl, from confidence.py
CONFIDENCE = paths.DATA / "confidence.jsonl"
PRODUCTION = 0.99   # live.THRESHOLD, the deployed probe threshold


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("’", "'")).split()


def token(word: str) -> str:
    return "".join(words(word))


def align(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment: pairs of (ref index, hyp index), None for a deletion or insertion.
    Among alignments of equal cost, the one with the most exact matches."""
    n, m = len(ref), len(hyp)
    d = [[(0, 0)] * (m + 1) for _ in range(n + 1)]   # (edits, -matches)
    for i in range(n + 1):
        d[i][0] = (i, 0)
    for j in range(m + 1):
        d[0][j] = (j, 0)
    step = lambda a, b: (0, -1) if a == b else (1, 0)
    plus = lambda x, y: (x[0] + y[0], x[1] + y[1])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(plus(d[i - 1][j], (1, 0)), plus(d[i][j - 1], (1, 0)),
                          plus(d[i - 1][j - 1], step(ref[i - 1], hyp[j - 1])))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == plus(d[i - 1][j - 1], step(ref[i - 1], hyp[j - 1])):
            pairs.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif i and d[i][j] == plus(d[i - 1][j], (1, 0)):
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]


DICT = Path("/usr/share/dict/words")
FILLERS = {"um", "uh", "yeah", "okay", "hey", "hello", "well", "yes", "like", "so"}


def _vocab() -> set[str]:
    return {w.strip().lower() for w in DICT.read_text().splitlines()} if DICT.exists() else set()


VOCAB = _vocab()


def known(word: str) -> bool:
    w = token(word)
    if "'" in w:  # a contraction or possessive: its stem must be a word ("haven't", not "nowhaven't")
        stem, _, tail = w.partition("'")
        return tail in {"s", "t", "re", "ve", "ll", "d", "m"} and (stem in VOCAB or stem + "'" + tail in VOCAB)
    return w in VOCAB or w in FILLERS


def repair(row: dict) -> dict:
    """Make the final text and the word list agree, in place. Rows recorded before
    confidence.glue can have two words run together where one streaming step ended ("longbut";
    the word list has them apart): split them. The word list itself sometimes cuts one word into
    pieces ("rec" "ycle"; the text has "recycle"): merge them, at the pieces' lowest confidence.
    A run is split only when it is not a word and every piece is."""
    said = row.get("words", [])
    if words(row["final"]) == words(" ".join(w["w"] for w in said)):
        return row
    text, merged, at = [], [], 0
    for tok in row["final"].split():
        need = token(tok)
        k, acc = at, ""
        while k < len(said) and len(acc) < len(need):
            acc += token(said[k]["w"])
            k += 1
        if acc != need:  # cannot line up: keep as is
            text.append(tok)
            merged.extend(said[at:at + 1])
            at += 1
            continue
        pieces = said[at:k]
        if len(pieces) > 1 and not known(tok) and all(known(p["w"]) for p in pieces):
            text.extend(p["w"].rstrip(".,!?;:") for p in pieces[:-1])
            text.append(pieces[-1]["w"].rstrip(".,!?;:") + tok[len(tok.rstrip(".,!?;:")):])
            merged.extend(pieces)
        else:
            text.append(tok)
            merged.append({**pieces[0], "w": tok, "conf": min(p["conf"] for p in pieces), "end": pieces[-1]["end"]})
        at = k
    merged.extend(said[at:])
    if words(" ".join(text)) == words(" ".join(w["w"] for w in merged)):
        row["final"], row["words"] = " ".join(text), merged
    return row


def conf_words(row: dict) -> list[tuple[str, float]]:
    """The final transcript's words with their confidence, split as `words` splits text."""
    out = []
    for w in row["words"]:
        for part in words(w["w"]):
            out.append((part, w["conf"]))
    return out


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg))


# ---- SpeechOcean762: does low confidence mark recognition errors and mispronunciations? ----

def so_load(split: str) -> list[dict]:
    rows = []
    for line in open(SO / f"speechocean-{split}.jsonl"):
        row = repair(json.loads(line))
        ref = [token(w["w"]) for w in row["ref"]]
        hyp = conf_words(row)
        row["pairs"] = align(ref, [w for w, _ in hyp])
        row["hyp"] = hyp
        row["garbled"] = ref != [w for w, _ in hyp]
        rows.append(row)
    return rows


def so_words(rows: list[dict]) -> list[dict]:
    """One entry per recognized word: its confidence, whether it is wrong (a substitution or an
    insertion), and the experts' accuracy for the word that was read there, if any."""
    out = []
    for row in rows:
        ref = [token(w["w"]) for w in row["ref"]]
        for i, j in row["pairs"]:
            if j is None:
                continue
            word, conf = row["hyp"][j]
            out.append({"conf": conf, "wrong": i is None or ref[i] != word,
                        "accuracy": row["ref"][i]["accuracy"] if i is not None else None})
    return out


def fit(table: list[dict]) -> tuple[float, float]:
    """The confidence threshold with the best F1 for "this word is misrecognized"."""
    best = (0.0, 0.0)
    for thr in [x / 200 for x in range(1, 200)]:
        tp = sum(w["conf"] < thr and w["wrong"] for w in table)
        fp = sum(w["conf"] < thr and not w["wrong"] for w in table)
        fn = sum(w["conf"] >= thr and w["wrong"] for w in table)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best[1]:
            best = (thr, f1)
    return best


def word_metrics(table: list[dict], thr: float) -> dict:
    tp = sum(w["conf"] < thr and w["wrong"] for w in table)
    fp = sum(w["conf"] < thr and not w["wrong"] for w in table)
    fn = sum(w["conf"] >= thr and w["wrong"] for w in table)
    return {"words": len(table), "wrong": tp + fn, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "auroc": auroc([1 - w["conf"] for w in table if w["wrong"]], [1 - w["conf"] for w in table if not w["wrong"]])}


def by_accuracy(table: list[dict], thr: float) -> list[dict]:
    """Words read where the experts scored the reading 0-10: how often each band is held below thr."""
    bands = [(0, 4), (5, 6), (7, 8), (9, 10)]
    out = []
    for lo, hi in bands:
        sel = [w for w in table if w["accuracy"] is not None and lo <= w["accuracy"] <= hi]
        if sel:
            out.append({"accuracy": f"{lo}-{hi}", "words": len(sel), "below": sum(w["conf"] < thr for w in sel) / len(sel),
                        "wrong": sum(w["wrong"] for w in sel) / len(sel),
                        "mean_conf": sum(w["conf"] for w in sel) / len(sel)})
    return out


# ---- grammar: the deployed corrector, with and without the gate ----

def probe_scores(texts: list[str]) -> dict[str, float]:
    """The probe's P(Yes) for each text, through the benchmark's score cache (GPU if new)."""
    from grammar_bench import evaluate
    return evaluate.scores_for("probe", [{"prefixes": sorted(set(texts))}])


def confirmations(texts: list[str]) -> dict[str, dict]:
    """The cloud check's verdict for each text, through confirm.py's cache (calls only new ones)."""
    from grammar_bench import live as grammar
    from grammar_bench.live import Corrector
    from grammar_bench.confirm import cache_path

    cache = cache_path()
    raw = json.loads(cache.read_text()) if cache.exists() else {}
    todo = sorted(set(texts) - raw.keys())
    if todo:
        corrector = Corrector(os.environ["ANTHROPIC_API_KEY"])
        with ThreadPoolExecutor(8) as pool:
            for text, verdict in zip(todo, pool.map(corrector.ask, todo)):
                if verdict is not None:
                    raw[text] = verdict
        cache.write_text(json.dumps(raw))
    return {t: grammar.clean(t, raw.get(t) or {}) for t in texts}


def doubt(hyp: list[tuple[str, float]], verdict: dict | None) -> tuple[float, str]:
    """(lowest confidence, the word it belongs to): over the words the correction calls wrong
    when it names them and they are found, else over every word."""
    if not hyp:
        return 0.0, ""
    if verdict and verdict.get("wrong"):
        bad = words(verdict["wrong"])
        said = [w for w, _ in hyp]
        for start in range(len(said) - len(bad) + 1):
            if said[start: start + len(bad)] == bad:
                span = hyp[start: start + len(bad)]
                conf, word = min((c, w) for w, c in span)
                return conf, word
    conf, word = min((c, w) for w, c in hyp)
    return conf, word


def decide(fired: bool, conf: float, thr: float | None) -> str:
    if not fired:
        return "silent"
    return "ask" if thr is not None and conf < thr else "correct"


def sentence_case(text: str) -> str:
    t = " ".join(text.lower().split())
    t = re.sub(r"\bi\b", "I", t)
    return t[:1].upper() + t[1:]


def so_grammar(rows: list[dict], thr: float) -> dict:
    """Real L2 speech read from a script. SpeechOcean762 has no grammar labels, and some scripts
    are themselves ungrammatical ("Jim wants have some pork"): scripts the corrector flags are
    set aside, and the rest are the reference. A correction of a transcript whose script the
    corrector passes is a false one; it always comes from a transcript that differs from the
    script, either because the recognizer misheard or because the learner misread or
    mispronounced. The experts' word scores tell the two apart: `fired_well_read` counts
    corrections where every script word the transcript lost or changed was scored >= 8 (the
    recognizer's doing), `fired_misread` those where one was scored <= 4."""
    hyps = [r["final"] for r in rows if r["final"]]
    refs = [sentence_case(r["text"]) for r in rows]
    scores = probe_scores(hyps + refs)
    flagged = [t for t in set(hyps + refs) if scores[t] >= PRODUCTION]
    verdicts = confirmations(flagged)
    out = {"utterances": len(rows), "script_flagged": 0, "recognition_flags": 0,
           "policies": {}}
    cases = []
    for r in rows:
        ref = sentence_case(r["text"])
        ref_fired = scores[ref] >= PRODUCTION and bool(verdicts.get(ref, {}).get("corrected"))
        hyp_fired = bool(r["final"]) and scores[r["final"]] >= PRODUCTION and bool(verdicts.get(r["final"], {}).get("corrected"))
        if ref_fired:
            out["script_flagged"] += 1
            continue
        verdict = verdicts.get(r["final"]) if hyp_fired else None
        hyp = conf_words(r)
        conf_t, word_t = doubt(hyp, verdict)
        conf_u, word_u = doubt(hyp, None)
        wrongs = {j for i, j in r["pairs"] if j is not None and (i is None or token(r["ref"][i]["w"]) != r["hyp"][j][0])}
        asked_wrong = None
        if hyp_fired:
            idx = [j for j, (w, c) in enumerate(hyp) if w == word_t and c == conf_t]
            asked_wrong = bool(idx) and idx[0] in wrongs
        lost = [r["ref"][i]["accuracy"] for i, j in r["pairs"]
                if i is not None and (j is None or token(r["ref"][i]["w"]) != r["hyp"][j][0])]
        cases.append({"id": r["id"], "fired": hyp_fired, "garbled": r["garbled"], "lost_min": min(lost, default=10), "conf_t": conf_t, "conf_u": conf_u,
                      "asked_word": word_t, "asked_word_wrong": asked_wrong,
                      "verdict": verdict, "final": r["final"], "text": r["text"]})
    out["recognition_flags"] = sum(c["fired"] for c in cases)
    out["fired_garbled"] = sum(c["fired"] and c["garbled"] for c in cases)
    out["fired_well_read"] = sum(c["fired"] and c["lost_min"] >= 8 for c in cases)
    out["fired_misread"] = sum(c["fired"] and c["lost_min"] <= 4 for c in cases)
    for name, key, t in (("no gate", "conf_u", None), ("utterance gate", "conf_u", thr), ("targeted gate", "conf_t", thr)):
        d = [decide(c["fired"], c[key], t) for c in cases]
        asks = [c for c, x in zip(cases, d) if x == "ask"]
        out["policies"][name] = {"false_corrections": d.count("correct"), "questions": d.count("ask"),
                                 "questions_on_a_misheard_word": sum(bool(c["asked_word_wrong"]) for c in asks)}
    out["fired_cases"] = [{"conf_u": c["conf_u"], "conf_t": c["conf_t"], "asked_word_wrong": c["asked_word_wrong"]}
                          for c in cases if c["fired"]]
    out["examples"] = [{k: c[k] for k in ("text", "final", "asked_word", "conf_t", "verdict")}
                       for c in cases if c["fired"]][:40]
    return out


def benchmark_rows(name: str) -> list[dict]:
    """One benchmark set's rows with the probe's final score (confirm.rows_of, in a child process)."""
    from grammar_bench.confirm import rows_of
    return rows_of(name)


def benchmark_grammar(thr: float) -> dict:
    """The deployed corrector on each benchmark set's test rows, run on the transcript the
    confidence run produced (its words carry the confidences the gate reads). A false correction
    is "misheard" when that transcript differs from what was said."""
    from grammar_bench.confirm import half

    conf = {}
    for line in open(CONFIDENCE):
        row = repair(json.loads(line))
        conf[row["id"]] = row
    report = {}
    for name in ("corpus", "natural", "clean"):
        said = {}
        for line in open(paths.DATA / f"{name}.jsonl"):
            d = json.loads(line)
            said[d["id"]] = d["text"]
        rows = [r for r in benchmark_rows(name) if r["split"] == "test"]
        # Clean rows of the "tune" half were read while writing the confirmation prompt (confirm.py).
        rows = [r for r in rows if (r["error"] or half(r["id"]) == "report") and r["id"] in conf]
        # The recorded trace's text when it has the same words (it keeps the recognizer's
        # punctuation as served in production), else the confidence run's.
        finals = {r["id"]: r["final"] if words(r["final"]) == words(conf[r["id"]]["final"]) else conf[r["id"]]["final"]
                  for r in rows}
        scores = probe_scores([f for f in finals.values() if f])
        flagged = [f for f in finals.values() if f and scores[f] >= PRODUCTION]
        verdicts = confirmations(flagged)
        cases = []
        for r in rows:
            final = finals[r["id"]]
            verdict = verdicts.get(final) if final and scores[final] >= PRODUCTION else None
            hyp = conf_words(conf[r["id"]])
            cases.append({"id": r["id"], "error": r["error"], "fired": bool(verdict and verdict.get("corrected")),
                          "misheard": words(final) != words(said[r["id"]]),
                          "differs_from_trace": words(final) != words(r["final"]),
                          "conf_t": doubt(hyp, verdict)[0], "conf_u": doubt(hyp, None)[0],
                          "final": final, "said": said[r["id"]], "verdict": verdict})
        out = {"utterances": len(cases), "errors": sum(c["error"] for c in cases),
               "misheard": sum(c["misheard"] for c in cases),
               "differs_from_trace": sum(c["differs_from_trace"] for c in cases), "policies": {}}
        for policy, key, t in (("no gate", "conf_u", None), ("utterance gate", "conf_u", thr), ("targeted gate", "conf_t", thr)):
            d = [decide(c["fired"], c[key], t) for c in cases]
            err = [x for c, x in zip(cases, d) if c["error"]]
            ok = [(c, x) for c, x in zip(cases, d) if not c["error"]]
            out["policies"][policy] = {
                "corrections_right": err.count("correct"), "questions_on_errors": err.count("ask"),
                "false_corrections": sum(x == "correct" for _, x in ok),
                "false_corrections_misheard": sum(x == "correct" and c["misheard"] for c, x in ok),
                "questions_on_clean": sum(x == "ask" for _, x in ok),
                "questions_on_clean_misheard": sum(x == "ask" and c["misheard"] for c, x in ok)}
        out["fired_cases"] = [{k: c[k] for k in ("error", "misheard", "conf_u", "conf_t")} for c in cases if c["fired"]]
        out["false_examples"] = [{k: c[k] for k in ("id", "said", "final", "conf_u", "conf_t", "verdict")}
                                 for c in cases if not c["error"] and c["fired"]]
        report[name] = out
    return report


def sweep(so_test: list[dict], thrs) -> list[dict]:
    """For the curves: word precision and recall on SpeechOcean test at each threshold."""
    table = so_words(so_test)
    return [{"threshold": t, **{k: v for k, v in word_metrics(table, t).items() if k != "auroc"}} for t in thrs]


def main() -> None:
    train, test = so_load("train"), so_load("test")
    thr, f1 = fit(so_words(train))
    table = so_words(test)
    utt_pos = [1 - min((c for _, c in r["hyp"]), default=0.0) for r in test if r["garbled"]]
    utt_neg = [1 - min((c for _, c in r["hyp"]), default=0.0) for r in test if not r["garbled"]]
    report = {
        "threshold": thr, "train_f1": round(f1, 4),
        "speechocean": {
            "test_utterances": len(test), "garbled": sum(r["garbled"] for r in test),
            "word_level": word_metrics(table, thr),
            "utterance_auroc": auroc(utt_pos, utt_neg),
            "by_expert_accuracy": by_accuracy(table, thr),
            "sweep": sweep(test, [x / 20 for x in range(1, 20)]),
        },
    }
    report["speechocean_grammar"] = so_grammar(test, thr)
    report["benchmark"] = benchmark_grammar(thr)
    (paths.RESULTS / "gate.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "speechocean_grammar"} | {
        "speechocean_grammar": {k: v for k, v in report["speechocean_grammar"].items() if k != "examples"}},
        indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
