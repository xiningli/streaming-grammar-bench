"""The streaming half of the corrector (ADR-042), scored on the recorded recognizer traces.

    python -m grammar_bench.early

Live, the backend scores each stable prefix with the probe and Flink's VerifierMonitor flags
the first one at or above the threshold (k = 1); the backend then asks Haiku for a correction
of that prefix at once (`Corrector.check(prefix, partial=True)`), before the visitor has
finished. At the turn, an early correction is used only if the words it calls wrong are still
in the final transcript; otherwise the final-transcript check (confirm.py) decides as before.

Reported on held-out rows: what the early path adds to the final check's false alarms (the
union is what a visitor hears), and how often a correction is ready before the speech ended
(prefix time + the measured cloud latency).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from grammar_bench import live as grammar
from grammar_bench import paths
from grammar_bench.confirm import cache_path, half, verdict_of
from grammar_bench.evaluate import upper

CLOUD_S = 0.9  # median Haiku latency measured for the confirmation (0.6-1.0 s)


def rows_of(name: str) -> list[dict]:
    code = (
        "import json\n"
        "from grammar_bench import evaluate\n"
        "rows = evaluate.load()\n"
        "cache = evaluate.scores_for('probe', rows)\n"
        "print(json.dumps([{'id': r['id'], 'error': r['error'], 'split': r['split'], 'prefixes': r['prefixes'],"
        " 'times': r['times'], 'speech_end': r['speech_end'], 'scores': [cache[p] for p in r['prefixes']]} for r in rows]))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "BENCHMARK_SET": name},
                          capture_output=True, text=True, check=True)
    rows = json.loads(done.stdout.strip().splitlines()[-1])
    for r in rows:
        r["set"] = name
    return rows


def words(s: str) -> str:
    import re
    return " ".join(re.sub(r"[^a-z' ]", " ", s.lower()).split())


def main() -> None:
    rows = [r for name in ("corpus", "natural", "clean") for r in rows_of(name) if r["split"] == "test"]
    final_verdicts = json.loads(cache_path().read_text())
    import hashlib
    path = paths.WORK / f"early-raw-{hashlib.sha1((grammar.CONFIRM + grammar.PARTIAL).encode()).hexdigest()[:10]}.json"
    early = json.loads(path.read_text()) if path.exists() else {}
    for r in rows:
        r["final"] = r["prefixes"][-1]
        # The monitor's flag: the first prefix, before the final, at or above the threshold.
        r["flag"] = next((i for i, (p, s) in enumerate(zip(r["prefixes"][:-1], r["scores"][:-1]))
                          if s >= grammar.THRESHOLD and len(p.split()) >= grammar.MIN_WORDS), None)
    todo = sorted({r["prefixes"][r["flag"]] for r in rows if r["flag"] is not None} - early.keys())
    print(f"{len(todo)} prefixes to confirm", flush=True)
    corrector = grammar.Corrector(os.environ["ANTHROPIC_API_KEY"])
    with ThreadPoolExecutor(8) as pool:
        for prefix, verdict in zip(todo, pool.map(lambda p: corrector.ask(p, partial=True), todo)):
            if verdict is not None:
                early[prefix] = verdict
    path.write_text(json.dumps(early))

    report = {}
    for label, subset in (("corpus", [r for r in rows if r["set"] == "corpus"]),
                          ("natural", [r for r in rows if r["set"] == "natural"]),
                          ("clean report half", [r for r in rows if not r["error"] and half(r["id"]) == "report"])):
        subset = [r for r in subset if r["error"] or half(r["id"]) == "report"]
        counts = {"final_only": [0, 0], "union": [0, 0]}  # [fired on errors, fired on clean]
        n_err = sum(r["error"] for r in subset)
        n_clean = len(subset) - n_err
        ready_before_end = used_early = 0
        for r in subset:
            fv = verdict_of(final_verdicts, r["final"])
            final_fired = r["scores"][-1] >= grammar.THRESHOLD and bool(fv.get("corrected"))
            ev = verdict_of(early, r["prefixes"][r["flag"]]) if r["flag"] is not None else None
            # Used only if the probe also flags the final transcript, so the early path never
            # corrects an utterance the final check's first stage would let pass.
            early_fired = bool(ev and ev.get("corrected") and r["scores"][-1] >= grammar.THRESHOLD
                               and f" {words(ev['wrong'])} " in f" {words(r['final'])} ")
            for key, fired in (("final_only", final_fired), ("union", final_fired or early_fired)):
                counts[key][0 if r["error"] else 1] += fired
            if early_fired:
                used_early += 1
                ready_before_end += r["times"][r["flag"]] + CLOUD_S < r["speech_end"]
        report[label] = {
            "errors": n_err, "clean": n_clean,
            "final_only": {"recall": counts["final_only"][0] / n_err if n_err else None,
                           "false_alarms": counts["final_only"][1], "fpr_upper": upper(counts["final_only"][1], n_clean) if n_clean else None},
            "with_early": {"recall": counts["union"][0] / n_err if n_err else None,
                           "false_alarms": counts["union"][1], "fpr_upper": upper(counts["union"][1], n_clean) if n_clean else None},
            "early_used": used_early, "early_ready_before_speech_end": ready_before_end,
        }
    (paths.RESULTS / "early.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
