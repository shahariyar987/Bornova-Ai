import pytest

from bornova.metrics import accuracy, cer, edit_distance, macro_f1, wer


def test_edit_distance_classic():
    assert edit_distance("kitten", "sitting") == 3


def test_cer_one_substitution():
    assert cer(["abc"], ["abd"]) == pytest.approx(1 / 3)


def test_cer_is_corpus_level_not_averaged():
    # 1 error in a 1-char line + 0 errors in a 9-char line = 1/10, not (1 + 0)/2
    assert cer(["a", "bcdefghij"], ["x", "bcdefghij"]) == pytest.approx(0.1)


def test_wer_bangla():
    assert wer(["সে বল নিয়ে খেলছে"], ["সে বল নিয়ে খেলে"]) == pytest.approx(1 / 4)


def test_perfect_prediction():
    assert cer(["আমি"], ["আমি"]) == 0.0 and wer(["আমি"], ["আমি"]) == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cer(["a", "b"], ["a"])


def test_accuracy_and_macro_f1():
    gold = ["মত_1", "মত_1", "মত_2", "মত_2"]
    pred = ["মত_1", "মত_2", "মত_2", "মত_2"]
    assert accuracy(gold, pred) == 0.75
    # মত_1: P=1, R=.5, F=.667 ; মত_2: P=.667, R=1, F=.8 -> mean .733
    assert macro_f1(gold, pred) == pytest.approx((2 / 3 + 0.8) / 2)


def test_matches_jiwer_if_installed():
    jiwer = pytest.importorskip("jiwer")
    refs = ["এই বিষয়ে আপনার মত কী", "সে বল নিয়ে খেলছে"]
    hyps = ["এই বিষয় আপনার মত কি", "সে বল নিয়ে খেলছে"]
    assert cer(refs, hyps) == pytest.approx(jiwer.cer(refs, hyps))
    assert wer(refs, hyps) == pytest.approx(jiwer.wer(refs, hyps))
