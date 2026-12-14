---
license: cc-by-4.0
language:
- en
pretty_name: Streaming grammar verifier benchmark
size_categories:
- 1K<n<10K
task_categories:
- text-classification
- automatic-speech-recognition
tags:
- grammatical-error-detection
- streaming
- speech
- language-learning
- evaluation
configs:
- config_name: corpus
  data_files:
  - split: test
    path: data/corpus.jsonl
- config_name: natural
  data_files:
  - split: test
    path: data/natural.jsonl
- config_name: clean
  data_files:
  - split: test
    path: data/clean.jsonl
- config_name: traces_corpus
  data_files:
  - split: test
    path: data/traces.jsonl
- config_name: traces_natural
  data_files:
  - split: test
    path: data/traces-natural.jsonl
- config_name: traces_clean
  data_files:
  - split: test
    path: data/traces-clean.jsonl
- config_name: sentences
  data_files:
  - split: train
    path: data/sentences.jsonl
- config_name: confidence
  data_files:
  - split: test
    path: data/confidence.jsonl
- config_name: speechocean_confidence
  data_files:
  - split: train
    path: data/speechocean-train.jsonl
  - split: test
    path: data/speechocean-test.jsonl
---

# Streaming grammar verifier benchmark

Data for scoring *streaming grammar verifiers*: systems that read the growing transcript of a
streaming speech recognizer and flag, as early as they can, that a spoken sentence is already
ungrammatical. Code, leaderboard and method: https://github.com/xiningli/streaming-grammar-bench

Each utterance comes with a recognizer trace (partial transcripts with the time each was known),
so a verifier is scored both on accuracy and on how long before the end of speech it fires.

## Configs

| Config | Rows | What |
|---|---|---|
| `corpus` | 1,196 | 556 utterances with one injected, prefix-decidable error (8 types) and 640 clean; `split` field gives train/dev/test |
| `natural` | 459 | learner-style sentences with errors of any kind (226 with an error); test only |
| `clean` | 3,050 | grammatical utterances only (ordinary, loose spoken, hard, corpus-like), for false alarms |
| `traces_*` | one per utterance | streaming recognizer output for each set: `events` (`t`, `text`), `final`, `speech_end`, `end_t`, `duration` |
| `sentences` | 2,089 | the correct sentences the corpus was built from |
| `confidence` | 4,705 | every utterance of the three sets, transcribed with word confidence on: `final`, `words` (`w`, `conf`, `start`, `end`) |
| `speechocean_confidence` | 2,500 + 2,500 | SpeechOcean762 (real non-native read speech for pronunciation assessment, no grammar labels; CC BY 4.0): `text` (the script), `speaker`, `age`, `accuracy`, `ref` (each script word with the experts' accuracy 0-10 and mispronunciation flag), and our recognizer's `final` and `words` with confidences |

The `split` column inside `corpus` is the benchmark's own train/dev/test split; the Hugging Face
split name is only a container. `audit*.json` (in `data/`) map each utterance id to an
independent judge's label, G (grammatical) or U (ungrammatical); utterances where it disagrees
with the label are excluded from scoring.

Fields of `corpus` and `natural`: `id`, `text` (what was spoken), `source` (the sentence before
an error was injected), `error`, `category`, `start`/`end` (word span of the wrong words),
`trigger` (the word that makes them wrong), `decidable_at` (the word index from which no
continuation can repair the prefix), `voice` (index of the synthetic voice), `split`.

## Provenance

- Sentences: generated with Qwen3-4B (Apache-2.0) and Claude Haiku 4.5.
- Labels: audited by Claude Sonnet.
- Speech: synthesized with Qwen3-TTS VoiceDesign voices described in text, several of them
  non-native; no recording of a real person. Audio is not included.
- Traces: NVIDIA Nemotron streaming ASR on that speech.
- `speechocean_confidence`: derived from SpeechOcean762 (Zhang et al., Interspeech 2021,
  https://www.openslr.org/101/, CC BY 4.0): its scripts and expert scores, with our
  recognizer's output on its audio (not included). Used for the confidence gate in the paper
  ("Ask Before You Correct", in the GitHub repository).

## Limitations

Errors are injected or model-written and the speech is synthetic; labels were checked by one
model judge, not people; English only. See the repository README for results and how to read
them (in particular, precision restated at a realistic 10% error rate).

## License

CC BY 4.0. Attribution: "Streaming grammar verifier benchmark, Xining Li, 2026". The
`speechocean_confidence` config is also derived from SpeechOcean762 (CC BY 4.0); attribute both.
