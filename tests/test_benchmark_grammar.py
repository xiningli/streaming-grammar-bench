"""Deterministic parts of the streaming grammar benchmark (benchmark/grammar, ADR-041)."""
import json
import random
import unittest

from grammar_bench.paths import DATA
from grammar_bench.survival import kept, norm
from grammar_bench.train_detector import spoken

from grammar_bench.inject import INJECTORS, inject
from grammar_bench.verifiers import Policy, both, either, monitor, stable


class Fixed:
    def __init__(self, name, scores):
        self.name, self.scores = name, scores

    def score(self, prefixes):
        return [self.scores[p] for p in prefixes]


class InjectTest(unittest.TestCase):
    def check(self, name, text, wrong, decidable_word):
        made = INJECTORS[name](text.split(), random.Random(0))
        self.assertIsNotNone(made, name)
        self.assertEqual(" ".join(made.words), wrong)
        self.assertEqual(made.words[made.decidable_at], decidable_word)
        self.assertEqual(made.category, name)

    def test_each_category_makes_a_prefix_decidable_error(self):
        self.check("do_agreement", "She doesn't like rain.", "She don't like rain.", "don't")
        self.check("be_agreement", "They are happy today.", "They is happy today.", "is")
        self.check("did_past", "Did you see the film?", "Did you saw the film?", "saw")
        self.check("perfect_form", "I have gone there before.", "I have went there before.", "went")
        self.check("double_comparative", "This one is better than that.", "This one is more better than that.", "better")
        self.check("article", "I saw an owl outside.", "I saw a owl outside.", "owl")

    def test_spellings_shared_by_base_and_past_are_never_errors(self):
        self.assertIsNone(INJECTORS["did_past"]("Did you read the book?".split(), random.Random(0)))

    def test_capitalized_words_are_names_not_verbs(self):
        self.assertIsNone(INJECTORS["modal_form"]("Can Go scale well?".split(), random.Random(0)))

    def test_have_got_and_have_to_are_left_alone(self):
        self.assertIsNone(INJECTORS["perfect_form"]("They have gotten much better.".split(), random.Random(0)))
        self.assertIsNone(INJECTORS["perfect_form"]("I have to come home.".split(), random.Random(0)))
        self.check("perfect_form", "I have never seen snow.", "I have never saw snow.", "saw")

    def test_the_committed_corpus_is_what_the_injectors_make(self):
        """Every error row is reproduced from its source by the current code, so a fix to an
        injector cannot leave stale (possibly grammatical) rows behind."""
        for row in map(json.loads, open(DATA / "corpus.jsonl")):
            if not row["error"]:
                continue
            made = INJECTORS[row["category"]](row["source"].split(), random.Random(0))
            self.assertIsNotNone(made, row["id"])
            self.assertNotEqual(row["text"], row["source"], row["id"])
            self.assertEqual((made.start, made.end, made.trigger), (row["start"], row["end"], row["trigger"]), row["id"])

    def test_inject_is_reproducible(self):
        a = inject("She doesn't think they are ready.", random.Random(3))
        b = inject("She doesn't think they are ready.", random.Random(3))
        self.assertEqual(a, b)


class SurvivalTest(unittest.TestCase):
    def test_an_error_whose_trigger_was_lost_did_not_survive(self):
        row = {"text": "I have saw a solar eclipse", "start": 2, "end": 3, "trigger": 1}
        self.assertFalse(kept(row, norm(row["text"]), norm("I saw a solar eclipse")))
        self.assertTrue(kept(row, norm(row["text"]), norm("I have saw a solar eclipse today")))

    def test_spoken_splits_hyphens_like_the_recognizer(self):
        self.assertEqual(spoken("plant-based,"), ["plant", "based"])
        self.assertEqual(spoken("—"), [])


class MonitorTest(unittest.TestCase):
    def test_latches_on_the_first_run_of_k(self):
        self.assertEqual(monitor([0.1, 0.9, 0.2, 0.9, 0.95, 0.1], Policy(0.8, 2)), 4)
        self.assertEqual(monitor([0.9, 0.1], Policy(0.8, 1)), 0)
        self.assertIsNone(monitor([0.79, 0.5], Policy(0.8, 1)))

    def test_stable_drops_the_word_that_may_still_change(self):
        self.assertEqual(stable("she don't li", False), "she don't")
        self.assertEqual(stable("she", False), "")
        self.assertEqual(stable("she don't like it", True), "she don't like it")

    def test_combinators(self):
        a, b = Fixed("a", {"x": 0.9, "y": 0.2}), Fixed("b", {"x": 0.6, "y": 0.7})
        self.assertEqual(both(a, b).score(["x", "y"]), [0.6, 0.2])
        self.assertEqual(either(a, b).score(["x", "y"]), [0.9, 0.7])
        self.assertEqual(both(a, b).name, "a+b")


if __name__ == "__main__":
    unittest.main()
