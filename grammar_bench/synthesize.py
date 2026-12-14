"""Speak the corpus with Qwen3-TTS VoiceDesign (Apache-2.0), one designed voice per utterance,
none of them the owner's (ADR-041). Writes 16 kHz mono wavs next to the corpus.

Runs in the environment that has `qwen-tts` installed:
    python3 -m grammar_bench.synthesize --corpus grammar_bench/data/corpus.jsonl --audio .tools/grammar_bench/audio
"""
from __future__ import annotations

import argparse
import json
import os
from math import gcd

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from scipy.signal import resample_poly

    from grammar_bench.corpus import VOICES

    os.makedirs(args.audio, exist_ok=True)
    rows = [json.loads(line) for line in open(args.corpus)]
    todo = [r for r in rows if not os.path.exists(os.path.join(args.audio, r["id"] + ".wav"))]
    model = Qwen3TTSModel.from_pretrained(
        snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", local_files_only=True),
        device_map="cuda", dtype=torch.bfloat16)
    torch.manual_seed(41)
    for at in range(0, len(todo), args.batch):
        batch = todo[at: at + args.batch]
        wavs, rate = model.generate_voice_design(
            text=[r["text"] for r in batch], instruct=[VOICES[r["voice"]] for r in batch], language="English")
        g = gcd(16000, rate)
        for row, wav in zip(batch, wavs):
            audio = resample_poly(np.asarray(wav, dtype=np.float32), 16000 // g, rate // g)
            # A short lead-in and tail of silence, as the page's detector would cut it.
            audio = np.concatenate([np.zeros(3200, np.float32), audio, np.zeros(8000, np.float32)])
            sf.write(os.path.join(args.audio, row["id"] + ".wav"), audio, 16000, subtype="PCM_16")
        print(f"{min(at + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
