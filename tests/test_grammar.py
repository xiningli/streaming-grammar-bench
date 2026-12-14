import time
import unittest
from unittest.mock import patch

from grammar_bench import live as grammar
from grammar_bench import verifiers


class GrammarTests(unittest.TestCase):
    def test_the_probe_asks_what_the_benchmark_scored(self):
        self.assertEqual(grammar.PROBE, verifiers.PROBE)

    def test_a_correction_must_change_words_really_said(self):
        text = 'he have worked here for two years'
        ok = {'category': 'agreement', 'corrected': 'He has worked here for two years.', 'wrong': 'have worked', 'right': 'has worked'}
        self.assertEqual(grammar.clean(text, ok)['right'], 'has worked')
        self.assertIsNone(grammar.clean(text, {**ok, 'corrected': 'He have worked here for two years.'})['corrected'])
        self.assertIsNone(grammar.clean(text, {**ok, 'wrong': 'has been'})['corrected'])
        self.assertIsNone(grammar.clean(text, {**ok, 'category': 'word choice'})['corrected'])
        self.assertIsNone(grammar.clean(text, {**ok, 'right': 'have worked'})['corrected'])
        self.assertIsNone(grammar.clean(text, {'corrected': None})['corrected'])
        # Review of ADR-042: whole words only, and the right words must be in the correction.
        self.assertIsNone(grammar.clean('this car are red', {**ok, 'corrected': 'This car is red.', 'wrong': 'is', 'right': 'are'})['corrected'])
        self.assertIsNone(grammar.clean('the data looks fine to me', {**ok, 'corrected': 'The data look fine.', 'wrong': 'a', 'right': 'the'})['corrected'])
        self.assertIsNone(grammar.clean(text, {**ok, 'right': ''})['corrected'])
        self.assertIsNone(grammar.clean(text, {**ok, 'right': 'had worked'})['corrected'])

    def test_the_probe_gates_the_cloud(self):
        asked = []
        with patch.object(grammar._corrector, 'check', lambda text: asked.append(text) or {'corrected': None}):
            self.assertEqual(grammar.assess('hi there')['result'], 'skipped')
            self.assertEqual(grammar.assess('the team are great', lambda p: 0.2)['result'], 'passed')
            self.assertEqual(asked, [])
            self.assertEqual(grammar.assess('the team are great', lambda p: 0.999)['result'], 'declined')
            # No probe (the local model is not loaded, or busy): the cloud alone decides.
            self.assertEqual(grammar.assess('the team are great', lambda p: None)['result'], 'declined')
            self.assertEqual(grammar.assess('the team are great')['result'], 'declined')
            self.assertEqual(grammar.assess('the team are great', lambda p: 1 / 0)['result'], 'declined')
        self.assertEqual(len(asked), 4)
        verdict = {'corrected': 'He has gone.', 'wrong': 'have', 'right': 'has', 'category': 'agreement'}
        with patch.object(grammar._corrector, 'check', lambda text: verdict):
            out = grammar.assess('he have gone home', lambda p: 1.0)
        self.assertEqual((out['result'], out['verdict']), ('confirmed', verdict))
        with patch.object(grammar._corrector, 'check', lambda text: None):
            self.assertEqual(grammar.assess('he have gone home')['result'], 'failed')
        with patch.object(grammar, 'ENABLED', False):
            self.assertEqual(grammar.assess('he have gone home', lambda p: 1.0)['result'], 'skipped')

    def test_a_turn_waits_only_on_a_probe_that_saw_a_mistake(self):
        verdict = {'corrected': 'He has gone.', 'wrong': 'have', 'right': 'has', 'category': 'agreement'}
        with patch.object(grammar._corrector, 'check', lambda text: verdict):
            passed = grammar.start('the team are great', lambda p: 0.1)
            self.assertTrue(passed.done())
            self.assertEqual(passed.outcome()['result'], 'passed')
            flagged = grammar.start('he have gone home', lambda p: 1.0)
            self.assertTrue(flagged.blocking)
            self.assertEqual(flagged.outcome()['result'], 'confirmed')
            unprobed = grammar.start('he have gone home', None)
            self.assertFalse(unprobed.blocking)
            self.assertEqual(unprobed.outcome()['result'], 'confirmed')

    def test_a_stale_check_is_dropped(self):
        self.assertEqual(grammar._confirm('he have gone', 1.0, queued=time.monotonic() - grammar.STALE_S - 1)['result'], 'stale')

    def test_no_key_no_call(self):
        self.assertIsNone(grammar.Corrector('').check('he have gone'))


if __name__ == '__main__':
    unittest.main()


class EarlyTests(unittest.TestCase):
    VERDICT = {'corrected': 'Did you face problems when you were coding', 'wrong': 'you was', 'right': 'you were', 'category': 'agreement'}
    TEXT = 'did you face problems when you was coding'

    def setUp(self):
        for state in (grammar._early, grammar._answered, grammar._scored):
            state.clear()
            self.addCleanup(state.clear)

    def flag(self, verdict, session='s1', utterance=1, prefix='did you face problems when you was'):
        with patch.object(grammar._corrector, 'check', lambda text, partial=False: verdict):
            grammar.flagged(session, utterance, prefix)
            if session in grammar._early:
                grammar._early[session][2].result(5)

    def test_an_early_correction_is_used_when_the_final_probe_agrees(self):
        self.flag(self.VERDICT)
        with patch.object(grammar._corrector, 'check', lambda text: self.fail('no second cloud call')):
            check = grammar.start(self.TEXT, lambda p: 1.0, 's1', 1)
        self.assertTrue(check.done())
        self.assertEqual((check.outcome()['result'], check.outcome()['early']), ('confirmed', True))
        self.assertNotIn('s1', grammar._early, 'used once')

    def test_an_early_correction_belongs_to_its_utterance(self):
        # Re-review of ADR-042: a session-only key let utterance 1's correction reach turn 2.
        self.flag(self.VERDICT, utterance=1)
        with patch.object(grammar._corrector, 'check', lambda text: {'corrected': None}):
            self.assertEqual(grammar.start(self.TEXT, lambda p: 1.0, 's1', 2).outcome()['result'], 'declined')
        self.assertNotIn('s1', grammar._early, 'used up by any turn of the session')

    def test_a_flag_after_its_turn_started_is_ignored(self):
        with patch.object(grammar._corrector, 'check', lambda text: {'corrected': None}):
            grammar.start(self.TEXT, lambda p: 0.1, 's1', 3)
        self.flag(self.VERDICT, utterance=3)
        self.flag(self.VERDICT, utterance=2)
        self.assertNotIn('s1', grammar._early)
        self.flag(self.VERDICT, utterance=4)
        self.assertIn('s1', grammar._early)

    def test_an_early_correction_never_overrides_the_final_probe(self):
        self.flag(self.VERDICT)
        self.assertEqual(grammar.start(self.TEXT, lambda p: 0.1, 's1', 1).outcome()['result'], 'passed')
        self.flag(self.VERDICT, utterance=2)
        # Without a probe score the early path is not used: the cloud checks the final words.
        with patch.object(grammar._corrector, 'check', lambda text: {'corrected': None}):
            self.assertEqual(grammar.start(self.TEXT, None, 's1', 2).outcome()['result'], 'declined')

    def test_the_producers_final_score_stands_in_for_a_busy_probe(self):
        grammar.scored('s1', 5, self.TEXT, 1.0)
        self.flag(self.VERDICT, utterance=5)
        check = grammar.start(self.TEXT, lambda p: None, 's1', 5)
        self.assertEqual((check.outcome()['result'], check.outcome().get('early')), ('confirmed', True))
        grammar.scored('s1', 6, 'other words entirely here', 0.01)
        with patch.object(grammar._corrector, 'check', lambda text: {'corrected': None}):
            # A score of different words is not used.
            self.assertEqual(grammar.start(self.TEXT, lambda p: None, 's1', 6).outcome()['result'], 'declined')

    def test_an_early_correction_must_still_apply(self):
        self.flag(self.VERDICT)
        # The visitor corrected themselves: the wrong words are no longer in the final transcript.
        with patch.object(grammar._corrector, 'check', lambda text: {'corrected': None}):
            out = grammar.start('did you face problems when you were coding', lambda p: 1.0, 's1', 1).outcome()
        self.assertEqual(out['result'], 'declined')

    def test_one_cloud_call_per_utterance(self):
        calls = []
        with patch.object(grammar._corrector, 'check', lambda text, partial=False: calls.append(partial) or self.VERDICT):
            grammar.flagged('s1', 1, 'did you face problems when you was')
            grammar.flagged('s1', 1, 'did you face problems when you was coding')
            grammar._early['s1'][2].result(5)
        self.assertEqual(calls, [True])


class ForgetTests(unittest.TestCase):
    def test_a_closed_link_leaves_nothing_behind(self):
        grammar.scored('gone', 1, 'some words here', 0.5)
        with patch.object(grammar._corrector, 'check', lambda text, partial=False: {'corrected': None}):
            grammar.flagged('gone', 2, 'did you face problems when you was')
        grammar.start('some words here', lambda p: 0.1, 'gone', 1)
        grammar.forget('gone')
        self.assertFalse(any('gone' in state for state in (grammar._early, grammar._answered, grammar._scored)))


class SelfCorrectionTests(unittest.TestCase):
    """The local model's own corrections, seen live on 2026-12-13, are dropped; the remark is not."""

    def test_the_models_own_corrections_are_recognized(self):
        for s in ("Got it—“I go” every day, not “I go to” with a past tense.",
                  "Quick tip: “I’ve gone”, not “I have went”.",
                  "“Did you see”, not “Did you saw”.",
                  'You said "go" but it should be "goes".'):
            self.assertTrue(grammar.self_correction(s), s)

    def test_the_remark_and_ordinary_answers_are_kept(self):
        self.assertFalse(grammar.self_correction(grammar.remark({"right": "I go", "wrong": "I goes"})))
        for s in ("Oh, they were really happy with the—what was it?", "Not bad at all!",
                  'I do not know "Robson" well.', "Ah, I see—“They were really happy with the”…"):
            self.assertFalse(grammar.self_correction(s), s)
