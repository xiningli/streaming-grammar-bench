# Streaming grammar verifier benchmark

How early, and how reliably, can a system tell that a learner's spoken sentence is
ungrammatical, while the sentence is still being spoken?

A *streaming verifier* reads the growing transcript of a streaming speech recognizer and
says, as early as it can, that what has been said is already wrong. The target is high
precision at modest recall: it should fire only on *bad prefixes*, prefixes no continuation
can repair ("she don't…", "did you saw…"), so a verdict given mid-sentence is still right
when the sentence ends.

The benchmark scores a verifier on two things together:

- **When**: the share of correct flags raised before the speech ended, and the median lead
  (seconds between the flag and the end of speech). Times are those of the recorded
  recognizer: when each partial transcript was known, recognizer compute included. A
  verifier's own compute time is not included and must be added.
- **How reliably**: precision with its Wilson 95% lower bound, recall, and the false-alarm
  rate on grammatical speech with its 95% upper bound. Precision is also restated at a 10%
  base rate (P@10%: what share of flags would be right if one utterance in ten held an
  error), using the upper bound of the false-alarm rate. A clean set with no false alarm
  proves a bounded rate, not zero.

## Results

The full table is in [`results/LEADERBOARD.md`](results/LEADERBOARD.md). Thresholds are fitted
on the corpus train and dev splits and applied unchanged to the test split and the other sets.
False alarms are pooled over every clean test utterance of every set (3,304).

Best lines by P@10%:

| Set | Verifier @ target | Precision (≥, 95%) | Recall | P@10% | Flagged before the end | Median lead |
|---|---|---|---|---|---|---|
| Corpus (injected errors, test split) | own-no-agreement@0.95 | 1.000 (≥ 0.927) | 0.441 | 0.80 | 100% | +1.43 s |
| Corpus | own-full@0.98 | 0.989 (≥ 0.938) | 0.784 | 0.54 | 89% | +1.19 s |
| Natural (learner errors, out of distribution) | both@0.98 | 0.962 (≥ 0.914) | 0.658 | 0.53 | 74% | +0.59 s |
| Natural | probe@0.98 | 0.974 (≥ 0.926) | 0.580 | 0.45 | 89% | +1.29 s |

How to read this: on the test sets themselves precision is high, but grammatical speech is far
more common than ungrammatical speech in a real conversation. At a 10% error rate the best
verifier on natural learner errors is right about half the time it fires (P@10% ≈ 0.53): about
half of its flags would be false alarms. The detector that is nearly free of false alarms
(own-no-agreement) finds 8% of the natural errors. Most correct flags arrive before the speaker
has finished, typically half a second to a second and a half early.

Verifiers in the table:

- `probe`: zero-shot Qwen3-4B asked whether the final word of a prefix makes it ungrammatical.
- `ged`: [gotutiyan/token-ged-electra-large-bin](https://huggingface.co/gotutiyan/token-ged-electra-large-bin),
  a token-level error detector trained on learner essays. It is a third-party model under
  CC BY-NC-SA, used here for local comparison only; it is downloaded at run time and not
  included in this repository.
- `own-*`: a prefix-aware detector fine-tuned from `google/electra-large-discriminator` on
  Tatoeba sentences with injected errors (`grammar_bench/train_detector.py`). The trained
  weights are not included; `own-no-agreement` leaves subject-verb agreement out of training.
- `both` / `own-full+probe`: both verifiers must agree.

## Ask before you correct: recognizer confidence and depth pruning

The paper in [`paper/main.pdf`](paper/main.pdf) (source in `paper/`) adds two studies on top of
the benchmark.

**A confidence gate.** Before a correction is spoken, the tutor checks the recognizer's word
confidences (NeMo entropy-based confidence, the same streaming recognizer as the traces). If any
word is below τ = 0.20 (fitted on SpeechOcean762 train), the tutor asks "Did you say *X*?"
instead of correcting.

| | Without the gate | Utterance gate |
|---|---|---|
| Read L2 speech (SpeechOcean762 test, scripts the corrector passes): false corrections | 263 of 2,230 (11.8%) | 20 (0.9%); 243 become questions |
| Benchmark, ungrammatical (corpus + natural test): right corrections | 206 | 182 (+24 questions) |
| Benchmark, grammatical (clean test): false corrections | 31 of 1,492 | 23 (+8 questions) |

SpeechOcean762 is a pronunciation corpus of scripts read aloud: it has no grammar labels, so it
measures only false corrections. All 263 are made on a transcript that differs from the script;
in 133 the experts scored every changed word as well pronounced (the recognizer misheard), in 88
at least one as badly pronounced (the learner's reading contributed).

Word confidence finds misrecognized words with AUROC 0.815 on real non-native read speech, and
utterances with any recognition error with AUROC 0.849. On synthesized speech the gate helps
little: misrecognitions of synthesized voices are confident, and homophones ("need dough" for
"knead dough") are invisible to confidence.

**Depth pruning.** The Qwen3-4B probe's layers are ranked by block influence; removing the 16
least influential of 36 and healing with LoRA by distilling the full probe's Yes–No logit
margin keeps recall on natural errors at a 5% false-alarm budget (0.472 vs. 0.487, paired
bootstrap difference [−0.06, +0.07]) at 17.9 ms instead of 26.0 ms per prefix. Distilling
P(Yes) with KL does not (0.280): the deployed threshold sits where P(Yes) is within 1e-7 of 1.

Figures (PDF, PNG and a CSV of each figure's numbers) are in `results/figures/`; the result files
are `results/gate.json`, `results/opcurve.json`, `results/prune-latency.json` and the pruned
models' lines in `results/report*.json`.

Reproduce from the committed data (CPU, plus a GPU for any probe scores not cached, and
`ANTHROPIC_API_KEY` for the corrector's confirmations):

```bash
python -m grammar_bench.gate        # results/gate.json
python -m grammar_bench.prune order # results/prune-order.json (committed)
python -m grammar_bench.heal --k 16 --loss margin
python -m grammar_bench.evaluate --verifiers probe-logit probe-p16-logit probe-p16m-logit
python -m grammar_bench.opcurve probe-logit probe-p16-logit probe-p16m-logit
python -m grammar_bench.prune latency
python -m grammar_bench.figures     # results/figures/
python -m grammar_bench.paper paper/ && (cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
```

The gate's word repair uses `/usr/share/dict/words` when present (to tell a word the recognizer
split, "rec ycle", from two words run together, "longbut").

## Data

All in `data/` (CC BY 4.0, see `DATA_LICENSE`). Also on Hugging Face: [xiningli/streaming-grammar-bench](https://huggingface.co/datasets/xiningli/streaming-grammar-bench) (card in `hf/README.md`).

| File | Rows | What |
|---|---|---|
| `sentences.jsonl` | 2,089 | correct sentences generated with Qwen3-4B, the source of the corpus |
| `corpus.jsonl` | 1,196 | 556 with one injected, prefix-decidable error (8 types; the wrong words `start..end`, the word that makes them wrong `trigger`, the word index from which the error is decidable `decidable_at`) and 640 clean; train/dev/test split |
| `natural.jsonl` | 459 | learner-style sentences with errors of any kind, written by Claude Haiku 4.5; test only |
| `clean.jsonl` | 3,050 | grammatical utterances only, for a tight false-alarm bound: ordinary, loose spoken, *hard* (grammatical constructions a careless checker flags) and corpus-like lines |
| `traces*.jsonl` | one per utterance | what a streaming recognizer (NVIDIA Nemotron streaming ASR) produced from synthetic speech of each utterance, partial by partial: `t` is when a partial was known, `speech_end` when the speech ended |
| `audit*.json` | one per utterance | an independent judge's (Claude Sonnet) grammatical / ungrammatical label; utterances where it disagrees with the label are left out of scoring, and the count is reported |
| `confidence.jsonl` | 4,705 | every benchmark utterance's final transcript from the recognizer with word confidence on: each word with its confidence and times |
| `speechocean-{train,test}.jsonl` | 2,500 each | SpeechOcean762 (CC BY 4.0, see `DATA_LICENSE`): script, speaker, age, the experts' word scores, and our recognizer's transcript with word confidences; no audio |

The speech was synthesized with Qwen3-TTS VoiceDesign voices described in text
(`grammar_bench/corpus.py`, several of them non-native); no recording of a real person is used.
The audio itself is not included: the traces are what the benchmark replays.

## Running

Python 3.11+ with `numpy`, `scipy`, `torch` and `transformers` for the model verifiers (and `peft`, `bitsandbytes`, `scikit-learn`, `matplotlib` for the paper's studies). Score a
verifier on the committed traces (no recognizer, no audio, no GPU needed for a light verifier):

```bash
python -m grammar_bench.evaluate --verifiers probe ged both
BENCHMARK_SET=natural python -m grammar_bench.evaluate --verifiers probe ged both
BENCHMARK_SET=clean python -m grammar_bench.evaluate --verifiers probe ged both
```

Run the corpus first: the natural and clean sets reuse its fitted thresholds. A new verifier is
any object with a `name` and `score(prefixes) -> list[float]`, one score in [0, 1] per transcript
prefix, each prefix judged on its own; register it in `evaluate.py` (`scores_for`). Scores are
cached per verifier under `work/` (`BENCHMARK_WORK` moves it).

The monitor (`grammar_bench/verifiers.py`) replays each trace: it judges only the stable part of
each partial (the last word may still change), sees each distinct prefix once, fires when the
score holds over `k` consecutive prefixes, and latches.

Other scripts: `survival.py` (which injected errors survive the recognizer word for word),
`confirm.py` and `early.py` (a probe followed by a Claude Haiku confirmation, `live.py`; need
`ANTHROPIC_API_KEY`), and the data builders (`sentences.py`, `corpus.py`, `natural.py`,
`clean.py`, `audit.py`, `synthesize.py`, `transcribe.py`). `transcribe.py` needs a streaming
recognizer service that is not part of this repository.

Tests: `python -m pytest tests`.

## Not included

- The original system also replays these traces through a Flink job (`VerifierMonitor`) and
  requires the same verdicts as the Python monitor, in order and shuffled within the watermark
  bound. That job is part of a larger application and is not published here; `replay.py`
  still exports the event stream and expected verdicts it consumes.
- Audio, trained detector weights, and score caches.

## Limitations

- The errors are injected or written by a model, and the speech is synthetic. Real learners
  and real microphones will differ; the natural set is the closest proxy here and is where the
  verifiers do worst.
- Labels were checked by one model judge, not by people.
- Leads are measured from the recognizer's partials; the verifier's own latency is not included.
- The sets are English only.

## Citation

```
Xining Li. Streaming grammar verifier benchmark. 2026.
https://github.com/xiningli/streaming-grammar-bench

Xining Li. Ask Before You Correct: Recognizer Confidence and Depth Pruning for Real-Time
Spoken Grammar Feedback. 2026. paper/main.pdf in the repository above.
```

SpeechOcean762: Junbo Zhang et al. speechocean762: An Open-Source Non-native English Speech
Corpus for Pronunciation Assessment. Interspeech 2021.
