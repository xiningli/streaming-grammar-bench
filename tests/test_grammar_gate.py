"""The confidence gate's pieces: alignment, the doubted word, the fitted threshold."""
from grammar_bench import gate
from grammar_bench.gate import align, conf_words, decide, doubt, fit, sentence_case, so_words, token


def test_align_marks_substitutions_insertions_deletions():
    ref = "layla wants have some salad".split()
    hyp = "layla wants to have salad".split()
    pairs = align(ref, hyp)
    assert (None, 2) in pairs            # "to" inserted by the recognizer
    assert (3, None) in pairs            # "some" dropped
    assert (0, 0) in pairs and (4, 4) in pairs


def test_conf_words_splits_like_the_corrector():
    row = {"words": [{"w": "Lily,", "conf": 0.3}, {"w": "it's", "conf": 0.8}]}
    assert conf_words(row) == [("lily", 0.3), ("it's", 0.8)]
    assert token("TIME'S") == "time's"


def test_targeted_doubt_reads_only_the_corrected_words():
    hyp = [("laden", 0.09), ("is", 0.9), ("good", 0.6), ("at", 0.7), ("swim", 0.8)]
    assert doubt(hyp, {"wrong": "at swim"}) == (0.7, "at")
    assert doubt(hyp, None) == (0.09, "laden")              # utterance gate: the weakest word anywhere
    assert doubt(hyp, {"wrong": "not there"}) == (0.09, "laden")


def test_decide():
    assert decide(False, 0.0, 0.2) == "silent"
    assert decide(True, 0.1, 0.2) == "ask"
    assert decide(True, 0.3, 0.2) == "correct"
    assert decide(True, 0.0, None) == "correct"


def test_so_words_and_fit():
    row = {"ref": [{"w": "BILLY", "accuracy": 3}, {"w": "LIVED", "accuracy": 9}],
           "hyp": [("play", 0.05), ("lived", 0.6)]}
    row["pairs"] = align(["billy", "lived"], ["play", "lived"])
    table = so_words([row])
    assert table == [{"conf": 0.05, "wrong": True, "accuracy": 3}, {"conf": 0.6, "wrong": False, "accuracy": 9}]
    thr, f1 = fit(table)
    assert 0.05 < thr <= 0.6 and f1 == 1.0


def test_sentence_case():
    assert sentence_case("I THINK i CAN") == "I think I can"


def test_repair_splits_run_together_words_and_merges_pieces():
    row = {"final": "It was so longbut I recycle", "words": [
        {"w": w, "conf": c, "start": 0, "end": 0} for w, c in
        [("It", .9), ("was", .9), ("so", .9), ("long", .8), ("but", .7), ("I", .9), ("rec", .6), ("ycle", .3)]]}
    gate.repair(row)
    assert row["final"] == "It was so long but I recycle"
    assert [w["w"] for w in row["words"]][-1] == "recycle"
    assert row["words"][-1]["conf"] == .3
