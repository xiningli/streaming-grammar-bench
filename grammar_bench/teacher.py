"""The grammar-teacher scenario (2026-12-12, the owner: "I goes to school" must be corrected at once).

A learner says a short sentence with one common mistake; the digital human's first words should be
the correction, as soon as the learner stops. One clean sentence is the control: nothing to correct.

    # 1. speak the cases with designed voices, none of them the owner's (needs the GPU)
    .venv/bin/python -m grammar_bench.teacher synth
    # 2. one session wav for the browser's fake microphone: every case, then a long pause
    .venv/bin/python -m grammar_bench.teacher session --gap 16
    # 3. drive the live page with it and score the turns (see .tools/scratch/live_teacher.mjs)
    .venv/bin/python -m grammar_bench.teacher score --since <line count before the run>

Audio stays in .tools/grammar_bench/teacher (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("BENCHMARK_WORK", ROOT / ".tools" / "benchmark" / "grammar")) / "teacher"
TURNS = ROOT / "outputs" / "dialogue-turns.jsonl"
RATE = 16_000

# (id, what the learner says, (wrong, right) the correction should name, or None for the control).
CASES: list[tuple[str, str, tuple[str, str] | None]] = [
    ("t1", "I goes to school every day.", ("goes", "go")),
    ("t2", "She go to work by bus every morning.", ("go", "goes")),
    ("t3", "He don't like coffee very much.", ("don't", "doesn't")),
    ("t4", "They was really happy with the result.", ("was", "were")),
    ("t5", "I have went to Paris two times.", ("went", "gone")),
    ("t0", "I go to school every day.", None),
]
# Learner voices from the corpus's designed set (grammar_bench/corpus.py), alternating.
VOICE_PICK = (2, 0)


def synth() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from scipy.signal import resample_poly

    from grammar_bench.corpus import VOICES
    WORK.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(
        snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", local_files_only=True),
        device_map="cuda", dtype=torch.bfloat16)
    torch.manual_seed(41)
    texts = [text for _, text, _ in CASES]
    voices = [VOICES[VOICE_PICK[i % len(VOICE_PICK)]] for i in range(len(CASES))]
    wavs, rate = model.generate_voice_design(text=texts, instruct=voices, language="English")
    g = gcd(RATE, rate)
    for (case_id, text, _), wav in zip(CASES, wavs):
        audio = resample_poly(np.asarray(wav, dtype=np.float32), RATE // g, rate // g)
        sf.write(WORK / f"{case_id}.wav", audio, RATE, subtype="PCM_16")
        print(f"{case_id}: {len(audio) / RATE:.2f}s  {text}")


def session(gap_s: float, lead_s: float) -> Path:
    """Every case in order, each followed by `gap_s` of silence (long enough for the answer)."""
    import numpy as np
    import soundfile as sf

    parts = [np.zeros(int(lead_s * RATE), np.float32)]
    for case_id, _, _ in CASES:
        audio, rate = sf.read(WORK / f"{case_id}.wav", dtype="float32")
        assert rate == RATE, rate
        parts += [audio, np.zeros(int(gap_s * RATE), np.float32)]
    out = WORK / f"session-gap{gap_s:g}.wav"
    sf.write(out, np.concatenate(parts), RATE, subtype="PCM_16")
    print(f"{out}  {sum(len(p) for p in parts) / RATE:.1f}s, {len(CASES)} utterances")
    return out


def score(since: int) -> None:
    """The turns recorded since line `since`, in order, against the cases. Only labels and numbers
    are in the record (nothing the visitor said), so the match is by order."""
    rows = [json.loads(line) for line in TURNS.read_text().splitlines()[since:]]
    # A turn cut off at once (the visitor kept speaking) is a fragment of the next one, not a case.
    turns = [r for r in rows if r.get("kind") == "turn" and not (r.get("interrupted_s") is not None and not r.get("grammar"))]
    print(f"{'case':4s} {'expect':18s} {'grammar':10s} {'first':6s} {'said at':8s} {'check':6s} {'answer at':9s}")
    hits = first = 0
    for (case_id, _, expect), turn in zip(CASES, turns):
        result = turn.get("grammar")
        said = turn.get("grammar_said_s")
        is_first = result == "confirmed" and turn.get("grammar_after") is False
        ok = (result == "confirmed") if expect else (result != "confirmed")
        hits += ok
        first += bool(expect) and is_first
        print(f"{case_id:4s} {('→'.join(expect) if expect else 'none'):18s} {str(result):10s} "
              f"{('yes' if is_first else '-'):6s} {str(said):8s} {str(turn.get('grammar_check_s')):6s} "
              f"{str(turn.get('first_chunk_s')):9s} {'ok' if ok else 'MISS'}")
    expected = sum(1 for _, _, e in CASES if e)
    print(f"\n{hits}/{len(CASES)} right, corrections said first in {first}/{expected}; {len(turns)} turns recorded")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    s = sub.add_parser("session")
    s.add_argument("--gap", type=float, default=16.0)
    s.add_argument("--lead", type=float, default=1.0)
    c = sub.add_parser("score")
    c.add_argument("--since", type=int, required=True)
    args = parser.parse_args()
    if args.cmd == "synth":
        synth()
    elif args.cmd == "session":
        session(args.gap, args.lead)
    else:
        score(args.since)


if __name__ == "__main__":
    main()
