"""Export recorded traces as a Flink replay with golden verdicts (ADR-041).

Writes the event stream the Flink `VerifierMonitor` consumes, built from the benchmark's own
recorded recognizer traces and cached verifier scores, and the verdicts the Python monitor
(`verifiers.monitor`, the one the leaderboard is computed with) gives on the same data. The
Flink test replays the events, in order and shuffled within the watermark bound, and must
produce exactly the golden verdicts: the benchmark's numbers are then the operator's numbers.

Events keep every stable prefix the recognizer produced, repeats included, so the operator's
own de-duplication is under test too.

    .venv/bin/python -m grammar_bench.replay --out flink/src/test/resources/verifier-replay
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from grammar_bench import evaluate
from grammar_bench.paths import DATA, RESULTS
from grammar_bench.verifiers import Policy, monitor

VERIFIERS = ("own-full", "probe")
TARGET = "0.98"


def rows_of(name: str) -> list[dict]:
    os.environ["BENCHMARK_SET"] = name
    import importlib

    from grammar_bench import paths, survival
    importlib.reload(paths)
    importlib.reload(survival)
    importlib.reload(evaluate)
    return evaluate.load()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--clean", type=int, default=300, help="clean-set utterances to include")
    args = parser.parse_args()

    fitted = json.load(open(RESULTS / "report.json"))
    policies = {v: {"threshold": fitted[f"{v}@{TARGET}"]["threshold"], "consecutive": fitted[f"{v}@{TARGET}"]["consecutive"]}
                for v in VERIFIERS}
    rng = random.Random(41)
    traces = {}
    for tag in ("", "-natural", "-clean"):
        traces.update({t["id"]: t for t in map(json.loads, open(DATA / f"traces{tag}.jsonl"))})

    def inverted(row):  # a final stamped before the last partial: the case the monotonic rule exists for
        trace = traces[row["id"]]
        return any(e["t"] > trace["end_t"] for e in trace["events"])

    chosen = []
    for name in ("corpus", "natural", "clean"):
        rows = rows_of(name)
        keep = [r for r in rows if r["split"] == "test"] if name == "corpus" else rows
        if name == "clean":
            keep = rng.sample(rows, args.clean)
        ids = {r["id"] for r in keep}
        keep += [r for r in rows if inverted(r) and r["id"] not in ids]
        chosen += [(name, r) for r in keep]
    os.environ.pop("BENCHMARK_SET", None)
    caches = {v: evaluate.scores_for(v, [r for _, r in chosen]) for v in VERIFIERS}
    events, golden = [], []
    for name, row in chosen:
        trace = traces[row["id"]]
        session = f"replay-{name}"
        timed = evaluate.events_of(trace)
        raw = [(prefix, t, i == len(timed) - 1) for i, (prefix, t) in enumerate(timed)]
        times = [round(t * 1000) for _, t, _ in raw]
        assert times == sorted(times), f"{row['id']}: times must not decrease"  # VerifierMonitor relies on it
        for seq, (prefix, t, final) in enumerate(raw):
            events.append({"type": "verify", "session": session, "utterance": row["id"], "seq": seq,
                           "t": round(t * 1000), "prefix": prefix, "final": final,
                           "scores": {v: caches[v][prefix] for v in VERIFIERS}})
        # The golden verdicts come from the benchmark's own path: load()'s distinct prefixes and monitor().
        for v in VERIFIERS:
            fired = monitor([caches[v][p] for p in row["prefixes"]], Policy(**policies[v]))
            if fired is not None:
                golden.append({"type": "flag", "session": session, "utterance": row["id"], "verifier": v,
                               "t": round(row["times"][fired] * 1000), "prefix": row["prefixes"][fired], "index": fired})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"policies": policies, "target": TARGET, "utterances": len(chosen), "events": len(events),
               "inverted_finals": sum(inverted(r) for _, r in chosen)},
              open(out / "policy.json", "w"), indent=1)
    with open(out / "events.jsonl", "w") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")
    with open(out / "golden.jsonl", "w") as handle:
        for flag in golden:
            handle.write(json.dumps(flag) + "\n")
    print(f"{len(chosen)} utterances, {len(events)} events, {len(golden)} golden verdicts")


if __name__ == "__main__":
    main()
