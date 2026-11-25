import pytest

from bornova.charset import BLANK, Charset


def test_roundtrip():
    cs = Charset.from_texts(["আমি ভাত খাই।"])
    assert cs.decode(cs.encode("আমি ভাত খাই।")) == "আমি ভাত খাই।"


def test_blank_is_zero_and_not_a_character():
    cs = Charset.from_texts(["ab"])
    assert BLANK == 0 and len(cs) == 3 and 0 not in cs.encode("ab")


def test_ctc_greedy_collapses_repeats_and_drops_blanks():
    cs = Charset(["a", "b"])  # a=1, b=2
    assert cs.ctc_greedy_decode([1, 1, 0, 1, 2, 2, 0]) == "aab"


def test_unknown_character_is_reported():
    cs = Charset.from_texts(["ab"])
    with pytest.raises(KeyError, match=r"U\+0063"):
        cs.encode("abc")


def test_save_and_load(tmp_path):
    cs = Charset.from_texts(["মত বল"])
    cs.save(tmp_path / "charset.json")
    assert Charset.load(tmp_path / "charset.json").chars == cs.chars
