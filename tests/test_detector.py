from pathlib import Path

from bornova.lexicon import load_lexicon
from bornova.stage2.detector import Detector

LEXICON = Path(__file__).resolve().parents[1] / "lexicon" / "lexicon.yaml"


def detector():
    return Detector(load_lexicon(LEXICON))


def test_lexicon_loads_and_flags_ipa_difference():
    lex = load_lexicon(LEXICON)
    assert lex["মত"].ipa_differs


def test_finds_plain_lemma():
    hits = detector().find("এই বিষয়ে আপনার মত কী?")
    assert [(h.lemma, h.surface) for h in hits] == [("মত", "মত")]


def test_finds_suffixed_form():
    hits = detector().find("আমার মতে এটা ঠিক।")
    assert [(h.lemma, h.surface) for h in hits] == [("মত", "মতে")]


def test_does_not_match_inside_a_longer_word():
    assert detector().find("সবার মতামত নেওয়া হলো।") == []


def test_offsets_point_at_the_word():
    text = "সে বল নিয়ে খেলছে।"
    (hit,) = detector().find(text)
    assert text[hit.start:hit.end] == "বল"
