"""The deployed corrector, scored: the probe on the final transcript, then a cloud check.

    python -m grammar_bench.confirm            # all three sets, cached verdicts

The site corrects a visitor's grammar only when two independent checks agree: the probe
(verifiers.GrammarProbe, the resident Qwen3-4B) scores the utterance's final transcript at or
above a threshold, and Claude Haiku, asked for a correction, finds a clear mistake. The second
check runs only on what the first flagged. Haiku is called once for every utterance of every
set and split (threshold 0.0 is "Haiku alone"), and its raw answer cached; `grammar.clean` is
applied when scoring, so a stricter filter needs no new calls. A failed call is not cached. The
threshold is chosen on the corpus train+dev rows; every number reported is on held-out rows.

The confirmation prompt was revised by reading false alarms of clean rows in the `tune` half
(by id hash, across all sets). So every false-alarm count here uses only clean rows of the
`report` half: the clean set's, and the corpus and natural sets' own clean rows behind their
precision.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grammar_bench.live import Corrector
from grammar_bench import paths
from grammar_bench.evaluate import upper

THRESHOLDS = (0.0, 0.5, 0.9, 0.99, 0.999, 0.9999)
def cache_path() -> Path:
    """Raw verdicts depend on the confirmation prompt: a new prompt starts a new cache."""
    import hashlib
    from grammar_bench import live as grammar
    return paths.WORK / f"confirm-raw-{hashlib.sha1(grammar.CONFIRM.encode()).hexdigest()[:10]}.json"


def verdict_of(raw: dict, text: str) -> dict:
    """The deployed decision from a cached raw answer."""
    from grammar_bench import live as grammar
    return grammar.clean(text, raw.get(text) or {})


def half(uid: str) -> str:
    """Clean rows are split in two by id: the confirmation prompt was tuned looking only at
    false alarms of the "tune" half; the "report" half is what the README quotes."""
    import hashlib
    return "tune" if int(hashlib.sha1(uid.encode()).hexdigest(), 16) % 2 == 0 else "report"


def rows_of(name: str) -> list[dict]:
    """One set's rows with the probe's score on each final transcript. In a child process,
    because paths.SET and the modules that read it are fixed at import."""
    code = (
        "import json\n"
        "from grammar_bench import evaluate\n"
        "rows = evaluate.load()\n"
        "cache = evaluate.scores_for('probe', rows)\n"
        "print(json.dumps([{'id': r['id'], 'error': r['error'], 'split': r['split'], 'final': r['prefixes'][-1],"
        " 'probe_final': cache[r['prefixes'][-1]], 'style': r.get('style')} for r in rows]))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "BENCHMARK_SET": name},
                          capture_output=True, text=True, check=True)
    rows = json.loads(done.stdout.strip().splitlines()[-1])
    for r in rows:
        r["set"] = name
    return rows


def main() -> None:
    rows = [r for name in ("corpus", "natural", "clean") for r in rows_of(name)]
    cache = cache_path()
    verdicts = json.loads(cache.read_text()) if cache.exists() else {}
    corrector = Corrector(os.environ["ANTHROPIC_API_KEY"])
    todo = sorted({r["final"] for r in rows if r["probe_final"] >= THRESHOLDS[0]} - verdicts.keys())
    print(f"{len(todo)} transcripts to confirm", flush=True)
    failed = 0
    with ThreadPoolExecutor(8) as pool:
        for text, verdict in zip(todo, pool.map(corrector.ask, todo)):
            if verdict is None:
                failed += 1  # not cached: asked again next run
            else:
                verdicts[text] = verdict
    cache.write_text(json.dumps(verdicts))
    if failed:
        print(f"{failed} calls failed; their rows are scored as unconfirmed until a rerun", flush=True)

    def score(subset, thr, confirm):
        tp = fp = fn = tn = 0
        for r in subset:
            fired = r["probe_final"] >= thr and (not confirm or bool(verdict_of(verdicts, r["final"]).get("corrected")))
            if r["error"]:
                tp += fired; fn += not fired
            else:
                fp += fired; tn += not fired
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None, "fpr": fp / (fp + tn) if fp + tn else None,
                "fpr_upper": upper(fp, fp + tn) if fp + tn else None}

    report = {}
    clean_test = [r for r in rows if not r["error"] and r["split"] == "test"]
    held = lambda r: r["error"] or half(r["id"]) == "report"
    clean_tune = [r for r in clean_test if half(r["id"]) == "tune"]
    clean_report = [r for r in clean_test if half(r["id"]) == "report"]
    for thr in THRESHOLDS:
        for confirm in (False, True):
            key = f"probe>={thr}" + ("+haiku" if confirm else "")
            report[key] = {
                "dev_corpus": score([r for r in rows if r["set"] == "corpus" and r["split"] != "test"], thr, confirm),
                "test_corpus": score([r for r in rows if r["set"] == "corpus" and r["split"] == "test" and held(r)], thr, confirm),
                "test_natural": score([r for r in rows if r["set"] == "natural" and r["split"] == "test" and held(r)], thr, confirm),
                "all_clean_test": score(clean_test, thr, confirm),
                "clean_tune": score(clean_tune, thr, confirm),
                "clean_report": score(clean_report, thr, confirm),
            }
    out = paths.RESULTS / "confirm.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"{'policy':24} {'dev P':>6} {'dev R':>6} | {'corpus P':>8} {'R':>5} | {'natural P':>9} {'R':>5} | clean false alarms: tune half / report half")
    f = lambda x: "  -  " if x is None else f"{x:.3f}"
    for key, r in report.items():
        t, c = r["clean_tune"], r["clean_report"]
        print(f"{key:24} {f(r['dev_corpus']['precision']):>6} {f(r['dev_corpus']['recall']):>6} | "
              f"{f(r['test_corpus']['precision']):>8} {f(r['test_corpus']['recall']):>5} | "
              f"{f(r['test_natural']['precision']):>9} {f(r['test_natural']['recall']):>5} | "
              f"{t['fp']}/{t['fp'] + t['tn']} | {c['fp']}/{c['fp'] + c['tn']} (<{c['fpr_upper']:.2%})")


if __name__ == "__main__":
    main()
