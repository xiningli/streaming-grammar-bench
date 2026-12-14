"""Threshold-free comparison of verifiers: recall on natural learner errors against the false-alarm
rate on the clean set, as the threshold sweeps (one firing prefix suffices). The leaderboard
compares models at one fitted threshold each, which can hide that a model is merely more
conservative; this curve does not.

    python -m grammar_bench.opcurve probe probe-p8 probe-p8h ...   # -> results/opcurve.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from grammar_bench.paths import RESULTS


def peaks(name: str, verifiers: list[str]) -> list[dict]:
    """Each test row of a set: error label and, per verifier, its highest prefix score (from the
    score caches; a child process, because the set is fixed at import)."""
    code = (
        "import json, sys\n"
        "from grammar_bench import evaluate\n"
        "rows = [r for r in evaluate.load() if r['split'] == 'test']\n"
        "names = sys.argv[1:]\n"
        "caches = {n: evaluate.scores_for(n, rows) for n in names}\n"
        "print(json.dumps([{'error': r['error'], **{n: max(caches[n][p] for p in r['prefixes']) for n in names}} for r in rows]))\n"
    )
    done = subprocess.run([sys.executable, "-c", code, *verifiers], env={**os.environ, "BENCHMARK_SET": name},
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def curve(pos: list[float], neg: list[float]) -> list[tuple[float, float]]:
    """(false-alarm rate, recall) at every distinct threshold, highest threshold first."""
    out = []
    for thr in sorted(set(pos) | set(neg), reverse=True):
        out.append((sum(x >= thr for x in neg) / len(neg), sum(x >= thr for x in pos) / len(pos)))
    return out


def recall_at(pos, neg, budget: float) -> float:
    """Highest recall with a false-alarm rate <= budget (numpy arrays)."""
    import numpy as np

    neg = np.sort(neg)[::-1]
    allowed = int(np.floor(budget * len(neg) + 1e-9))
    # A threshold just above the (allowed+1)-th highest clean score; ties at it are excluded.
    if allowed >= len(neg):
        return 1.0
    thr = neg[allowed]
    return float((pos > thr).mean())


def bootstrap(natural, clean, names, base, budgets=(0.02, 0.05), reps: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over utterances (both sets resampled): 95% intervals of recall at each
    false-alarm budget and of its difference from the base verifier."""
    import numpy as np

    rng = np.random.default_rng(seed)
    pos = {n: np.array([r[n] for r in natural if r["error"]]) for n in names}
    neg = {n: np.array([r[n] for r in clean if not r["error"]]) for n in names}
    npos, nneg = len(pos[base]), len(neg[base])
    draws = {n: {b: [] for b in budgets} for n in names}
    for _ in range(reps):
        ip, ineg = rng.integers(0, npos, npos), rng.integers(0, nneg, nneg)
        for n in names:
            for b in budgets:
                draws[n][b].append(recall_at(pos[n][ip], neg[n][ineg], b))
    out = {}
    for n in names:
        out[n] = {}
        for b in budgets:
            d = np.array(draws[n][b])
            diff = d - np.array(draws[base][b])
            out[n][f"{b}"] = {"recall": recall_at(pos[n], neg[n], b), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                              "diff_vs_base": float(recall_at(pos[n], neg[n], b) - recall_at(pos[base], neg[base], b)),
                              "diff_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    return out


def main() -> None:
    verifiers = sys.argv[1:]
    natural, clean = peaks("natural", verifiers), peaks("clean", verifiers)
    report = {}
    for v in verifiers:
        pos = [r[v] for r in natural if r["error"]]
        neg = [r[v] for r in clean if not r["error"]]
        pts = curve(pos, neg)
        at = {f"recall_at_fpr_{b}": max((rec for fpr, rec in pts if fpr <= b), default=0.0) for b in (0.01, 0.02, 0.05)}
        report[v] = {"errors": len(pos), "clean": len(neg), **at,
                     "curve": [(round(f, 5), round(r, 5)) for f, r in pts if f <= 0.2]}
        print(v, {k: round(x, 3) for k, x in at.items()})
    logit = [v for v in verifiers if v.endswith("-logit")]
    if "probe-logit" in logit:
        report["_bootstrap"] = bootstrap(natural, clean, logit, "probe-logit")
        for v, d in report["_bootstrap"].items():
            print(v, {b: (round(x["recall"], 3), [round(c, 3) for c in x["ci"]], round(x["diff_vs_base"], 3),
                          [round(c, 3) for c in x["diff_ci"]]) for b, x in d.items()})
    (RESULTS / "opcurve.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
