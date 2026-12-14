"""Where the benchmark keeps things.

DATA is committed: the sentences, labels, label audits and the recorded recognizer traces, so a
new verifier can be scored on a laptop without a GPU, the voices or the recognizer. WORK is
not: the audio, the training sentences, trained models and per-verifier score caches
(BENCHMARK_WORK overrides it).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WORK = Path(os.environ.get("BENCHMARK_WORK", ROOT / "work"))

# The evaluation sets: "corpus" (injected errors, with spans and a dev/test split) and
# "natural" (learner errors written by another model; test only, scored with corpus thresholds).
SET = os.environ.get("BENCHMARK_SET", "corpus")
TAG = "" if SET == "corpus" else f"-{SET}"
