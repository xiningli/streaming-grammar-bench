"""Replay the recorded ASR traces through the verifiers and their monitor.

Precision is end to end: a clean utterance the ASR garbled and a verifier flagged is a false
alarm, because the visitor said nothing wrong. Thresholds are fitted on the train and dev splits
(nothing else uses them) for a target precision and reported on the held-out test split.
Precision is also restated at realistic base rates, from the 95% upper bound of the false-alarm
rate, since a small clean set with no false alarm proves less than "precision 1.0".

    .venv/bin/python -m grammar_bench.evaluate --verifiers probe ged both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from statistics import median

from grammar_bench.survival import audited, kept, norm
from grammar_bench.verifiers import Policy, monitor, stable
from grammar_bench.paths import DATA, RESULTS, SET, TAG, WORK

DROPPED = {"n": 0}


def load():
    # The audit is the label authority: rows where the judge disagrees with the label are left out.
    corpus, DROPPED["n"] = audited({r["id"]: r for r in map(json.loads, open(DATA / f"{SET}.jsonl"))})
    traces = {t["id"]: t for t in map(json.loads, open(DATA / f"traces{TAG}.jsonl"))}
    rows = []
    for uid, row in corpus.items():
        trace = traces[uid]
        # The monitor sees each distinct stable prefix once, when it first appears: a partial
        # that changed only in its unstable last word is no new evidence.
        prefixes, times = [], []
        for text, when in events_of(trace):
            if not prefixes or text != prefixes[-1]:
                prefixes.append(text)
                times.append(when)
        ref, hyp = norm(row["text"]), norm(trace["final"])
        rows.append({**row, "prefixes": prefixes, "times": times,
                     "survived": kept(row, ref, hyp) if row["error"] else None,
                     "garbled": not row["error"] and ref != hyp, "speech_end": trace["speech_end"]})
    return rows


def events_of(trace: dict) -> list[tuple[str, float]]:
    """An utterance's stable prefixes and when each was known, ending with the final. The
    recognizer's final can be stamped a few milliseconds before its last partial (compute time
    measured per step); it is the last event, so its time is never earlier than any before it."""
    partials = [(stable(e["text"], False), e["t"]) for e in trace["events"]]
    end = max([trace["end_t"]] + [t for _, t in partials])
    return partials + [(trace["final"], end)]


def fingerprint(name: str) -> str:
    """What the scores depend on, so a retrained model or an edited prompt is never served stale scores."""
    from grammar_bench import verifiers
    if name.startswith("own-"):
        weights = WORK / "models" / name[4:] / "model.safetensors"
        return f"{weights.stat().st_size}-{int(weights.stat().st_mtime)}"
    if name.endswith("-logit"):  # the same model scored by its Yes-No logit margin
        return fingerprint(name[:-len("-logit")]) + "-logit"
    if name.startswith("probe-p"):  # a depth-pruned probe: the prompt, the layer ranking and k
        from grammar_bench.prune import order
        key = verifiers.PROBE + json.dumps(order()["order"]) + name
        from grammar_bench.prune import parse
        k, healed = parse(name)
        if healed:  # healed: the adapter's weights
            from grammar_bench.heal import adapter_dir
            weights = adapter_dir(k, healed) / "adapter_model.safetensors"
            key += f"{weights.stat().st_size}-{int(weights.stat().st_mtime)}"
        return hashlib.sha1(key.encode()).hexdigest()[:10]
    source = verifiers.PROBE if name == "probe" else "gotutiyan/token-ged-electra-large-bin"
    return hashlib.sha1(source.encode()).hexdigest()[:10]


def scores_for(name: str, rows: list[dict]) -> dict[str, float]:
    path = WORK / f"scores-{name}-{fingerprint(name)}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted({p for r in rows for p in r["prefixes"]} - cache.keys())
    if todo:
        from grammar_bench import verifiers
        base = name[:-len("-logit")] if name.endswith("-logit") else name
        if base.startswith("probe-p"):
            from grammar_bench.prune import PrunedProbe, parse
            model = PrunedProbe(*parse(base))
            model.logit = base != name
        elif base == "probe" and base != name:
            model = verifiers.GrammarProbe()
            model.logit = True
        elif name.startswith("own-"):
            # Our own prefix-aware detector (verify/train_detector.py), by its model directory.
            model = verifiers.GrammarDetector(str(WORK / "models" / name[4:]))
        else:
            model = {"probe": verifiers.GrammarProbe, "ged": verifiers.GrammarDetector}[name]()
        for at in range(0, len(todo), 512):
            batch = todo[at: at + 512]
            cache.update(zip(batch, model.score(batch)))
            print(f"  {name}: {min(at + 512, len(todo))}/{len(todo)} prefixes", flush=True)
        json.dump(cache, open(path, "w"))
    return cache


def outcome(rows, column, policy):
    tp = fp = fn = tn = 0
    early, lead, alarms = 0, [], []
    for r in rows:
        fired = monitor(r[column], policy)
        if r["error"]:
            if fired is None:
                fn += 1
            else:
                tp += 1
                when = r["times"][fired]
                if when < r["speech_end"]:
                    early += 1
                lead.append(r["speech_end"] - when)
        else:
            fp += fired is not None
            tn += fired is None
            if fired is not None:
                alarms.append(r["id"])
    precision = tp / (tp + fp) if tp + fp else None   # nothing fired: no precision to claim
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "fpr": fpr,
            "fpr_upper": upper(fp, fp + tn), "precision_lower": lower(tp, tp + fp),
            "early": early / tp if tp else None, "lead_s": median(lead) if lead else None, "false_alarms": alarms}


def upper(k: int, n: int, z: float = 1.96) -> float:
    """Wilson 95% upper bound of a rate seen k times in n (0 in 125 still allows about 3%)."""
    if not n:
        return 1.0
    p = k / n
    return min(1.0, (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def lower(k: int, n: int) -> float | None:
    return None if not n else 1 - upper(n - k, n)


def at_base_rate(result, rate):
    """Precision if `rate` of utterances held an error, at the false-alarm rate's upper bound."""
    hit, false = rate * result["recall"], (1 - rate) * result["fpr_upper"]
    return hit / (hit + false) if hit + false else None


def fmt(x, spec=".3f"):
    return "n/a" if x is None else format(x, spec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifiers", nargs="+", default=["probe", "ged", "both"])
    parser.add_argument("--targets", nargs="+", type=float, default=[0.9, 0.95, 0.98])
    args = parser.parse_args()

    rows = load()
    print(f"{len(rows)} utterances after the audit ({DROPPED['n']} dropped); errors {sum(r['error'] for r in rows)}, "
          f"surviving the ASR {sum(bool(r['survived']) for r in rows)}, clean garbled by the ASR {sum(r['garbled'] for r in rows)}")
    wanted = set(args.verifiers) | ({"probe", "ged"} if "both" in args.verifiers else set())
    wanted |= {"probe"} if any(v.endswith("+probe") for v in args.verifiers) else set()
    base = {name: scores_for(name, rows) for name in sorted(wanted) if not name.endswith("+probe") and name != "both"}
    for r in rows:
        for name, cache in base.items():
            r[name] = [cache[p] for p in r["prefixes"]]
        if "probe" in base and "ged" in base:
            r["both"] = [min(a, b) for a, b in zip(r["probe"], r["ged"])]
        for name in args.verifiers:
            if name.endswith("+probe") and name[:-6] in base:
                r[name] = [min(a, b) for a, b in zip(r[name[:-6]], r["probe"])]
    dev = [r for r in rows if r["split"] in ("dev", "train")]
    test = [r for r in rows if r["split"] == "test"]
    report = {}
    for name in args.verifiers:
        # Every distinct score seen on the fitting rows is a candidate threshold.
        grid = sorted({x for r in dev for x in r[name]} | {0.5})
        print(f"\n== {name} ==")
        print(" target | thr  k | test P   R    R|survived  FPR (95% upper)  fired before end  lead   P@10%  P@3% (at the FPR bound)")
        for target in args.targets:
            best = None
            fitted = json.load(open(RESULTS / "report.json")) if SET != "corpus" else {}
            if f"{name}@{target}" in fitted:  # out-of-distribution sets reuse the corpus's thresholds
                best = (fitted[f"{name}@{target}"]["threshold"], fitted[f"{name}@{target}"]["consecutive"], None)
            for k in (() if SET != "corpus" else (1, 2)):
                for thr in grid:
                    result = outcome(dev, name, Policy(thr, k))
                    if (result["precision"] or 0) >= target and result["tp"] >= 5 and (best is None or result["recall"] > best[2]["recall"]):
                        best = (thr, k, result)
            if best is None:
                print(f"  {target:.2f}  | not reachable on dev")
                continue
            thr, k, _ = best
            result = outcome(test, name, Policy(thr, k))
            survived = [r for r in test if not r["error"] or r["survived"]]
            cond = outcome(survived, name, Policy(thr, k))
            per = {}
            for cat in sorted({r["category"] for r in test if r["error"]}):
                errs = [r for r in test if r["category"] == cat and r["survived"]]
                per[cat] = sum(monitor(r[name], Policy(thr, k)) is not None for r in errs) / len(errs) if errs else None
            styles = {}
            for r in test:
                if "style" in r:
                    hit = r["id"] in result["false_alarms"]
                    styles.setdefault(r["style"], [0, 0])
                    styles[r["style"]][0] += hit
                    styles[r["style"]][1] += 1
            report[f"{name}@{target}"] = {"false_alarms_by_style": styles,"threshold": thr, "consecutive": k, **result, "recall_given_survival": cond["recall"],
                                          "dropped_by_audit": DROPPED["n"], "recall_by_category_given_survival": per}
            lead = f"{result['lead_s']:+.2f}s" if result["lead_s"] is not None else "  -  "
            print(f"  {target:.2f}  | {thr:.4f} {k} | {fmt(result['precision'])} {result['recall']:.3f}  {cond['recall']:.3f}     "
                  f"{result['fpr']:.3f} (<{result['fpr_upper']:.3f})  {fmt(result['early'], '.0%')}   {lead}  "
                  f"{fmt(at_base_rate(result, .10), '.2f')}  {fmt(at_base_rate(result, .03), '.2f')}")
    # Runs accumulate: a verifier scored now replaces only its own entries.
    path = RESULTS / f"report{TAG}.json"
    merged = json.load(open(path)) if path.exists() else {}
    merged.update(report)
    json.dump(dict(sorted(merged.items())), open(path, "w"), indent=1)
    leaderboard()


SETS = (("", "Corpus (injected errors, test split)"), ("-natural", "Natural (learner errors, out of distribution)"),
        ("-clean", "Clean (grammatical only)"))


def pooled(reports: dict, key: str) -> dict:
    """False alarms over every clean test utterance of every set, at the one fitted threshold.
    None of them was used to fit it, so they pool into one tighter bound."""
    fp = sum(r[key]["fp"] for r in reports.values() if key in r)
    n = sum(r[key]["fp"] + r[key]["tn"] for r in reports.values() if key in r)
    return {"fp": fp, "n": n, "fpr_upper": upper(fp, n)}


def leaderboard() -> None:
    """results/LEADERBOARD.md from every report: one row per verifier and precision target."""
    lines = ["# Streaming grammar verifiers: leaderboard", "",
             "Generated by `grammar_bench/evaluate.py`. Thresholds are fitted on the corpus train+dev splits and scored "
             "on held-out test utterances whose label an independent judge confirmed. *Precision ≥* is the Wilson 95% lower "
             "bound; *P@10%* is precision if 10% of utterances held an error, at the 95% upper bound of the false-alarm rate. "
             "*Before end*: share of hits made before the speech ended (recognizer compute included, verifier compute not). "
             "*All clean* pools the false alarms of every clean test utterance of every set at the same threshold; *P@10%* "
             "uses that pooled bound with the set's own recall.", ""]
    reports = {tag: json.load(open(RESULTS / f"report{tag}.json")) for tag, _ in SETS if (RESULTS / f"report{tag}.json").exists()}
    for tag, title in SETS[:2]:
        if tag not in reports:
            continue
        report = reports[tag]
        lines += [f"## {title}", "", f"{next(iter(report.values()))['tp'] + next(iter(report.values()))['fn']} errors, "
                  f"{next(iter(report.values()))['fp'] + next(iter(report.values()))['tn']} clean; "
                  f"{next(iter(report.values()))['dropped_by_audit']} utterances of the set dropped by the audit.", "",
                  "| verifier @ target | threshold, k | precision | precision ≥ | recall | recall, error survived | false alarms (this set) | false alarms (all clean) | P@10% | before end | median lead |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]

        def p10(item):
            key, r = item
            return at_base_rate({"recall": r["recall"], "fpr_upper": pooled(reports, key)["fpr_upper"]}, .10)

        for key, r in sorted(report.items(), key=lambda kv: (-(p10(kv) or 0), -kv[1]["recall"])):
            lead = f"{r['lead_s']:+.2f} s" if r["lead_s"] is not None else "-"
            pool = pooled(reports, key)
            lines.append(f"| {key} | {r['threshold']:.4f}, {r['consecutive']} | {fmt(r['precision'])} | {fmt(r['precision_lower'])} | "
                         f"{r['recall']:.3f} | {r['recall_given_survival']:.3f} | {r['fp']}/{r['fp'] + r['tn']} | "
                         f"{pool['fp']}/{pool['n']} (<{pool['fpr_upper']:.2%}) | {fmt(p10((key, r)), '.2f')} | {fmt(r['early'], '.0%')} | {lead} |")
        lines.append("")
    if "-clean" in reports:
        report = reports["-clean"]
        styles = sorted({s for r in report.values() for s in r.get("false_alarms_by_style", {})})
        lines += ["## Clean set: false alarms by style", "",
                  f"{next(iter(report.values()))['tn'] + next(iter(report.values()))['fp']} grammatical utterances; "
                  f"{next(iter(report.values()))['dropped_by_audit']} dropped by the audit. *Hard* are grammatical "
                  "constructions a careless checker flags.", "",
                  "| verifier @ target | false alarms | rate < (95%) | " + " | ".join(styles) + " |",
                  "|---|---|---|" + "---|" * len(styles)]
        for key, r in sorted(report.items(), key=lambda kv: (kv[1]["fp"], kv[0])):
            by = r.get("false_alarms_by_style", {})
            lines.append(f"| {key} | {r['fp']}/{r['fp'] + r['tn']} | {r['fpr_upper']:.2%} | "
                         + " | ".join(f"{by[s][0]}/{by[s][1]}" if s in by else "-" for s in styles) + " |")
        lines.append("")
    (RESULTS / "LEADERBOARD.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
