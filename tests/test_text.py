from bornova.text import normalize, split_sentences


def test_precomposed_and_decomposed_ya_match():
    assert normalize("য়") == normalize("য়")  # য় two ways


def test_precomposed_rra_matches():
    assert normalize("ড়") == normalize("ড়")  # ড় two ways


def test_spaces_collapsed_and_trimmed():
    assert normalize("  আমি   ভাত খাই  ") == "আমি ভাত খাই"


def test_invisible_characters_removed():
    assert normalize("আমি​") == "আমি"


def test_pipe_becomes_danda():
    assert normalize("আমি ভাত খাই|") == "আমি ভাত খাই।"


def test_zwj_kept_by_default_and_removable():
    s = "র‍্য"
    assert "‍" in normalize(s)
    assert "‍" not in normalize(s, keep_zw_joiners=False)


def test_split_sentences():
    assert split_sentences("সে বল নিয়ে খেলছে। তোমার মত কী?") == ["সে বল নিয়ে খেলছে।", "তোমার মত কী?"]
