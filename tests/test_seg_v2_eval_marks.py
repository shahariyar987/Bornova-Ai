"""Segmentation v2, detector round 2: punctuation, struck-out words and cut-off marks."""
import numpy as np

from bornova.preprocess.page_eval import cut_marks, is_punct, punct_found, struck_hits


def test_is_punct():
    assert is_punct('।') and is_punct('?') and is_punct(' , ') and is_punct('"')
    assert not is_punct('অবস্থা') and not is_punct('অবস্থা?') and not is_punct('*') and not is_punct('')


def test_punct_found_needs_its_own_box():
    dari = [100, 10, 106, 40]
    assert punct_found([[100, 10, 107, 41]], [dari]).tolist() == [1, 1]
    assert punct_found([[20, 5, 110, 45]], [dari]).tolist() == [0, 1]       # swallowed by the word box
    assert punct_found([], [dari]).tolist() == [0, 1]


def test_struck_hits():
    s = [[0, 0, 50, 20]]
    assert struck_hits([[5, 2, 45, 18]], s).tolist() == [1, 1]
    assert struck_hits([[60, 0, 90, 20]], s).tolist() == [0, 1]


def test_cut_marks_top_and_bottom():
    g = np.full((100, 200), 230, np.uint8)
    g[30:60, 20:180] = 20                     # word body
    g[15:25, 150:165] = 20                    # a mark above (chandrabindu / reph)
    g[65:80, 40:55] = 20                      # a mark below (u-kar)
    gold = [[18, 12, 182, 82]]
    assert cut_marks(g, [[18, 12, 182, 82]], gold).tolist() == [1, 0, 0, 0]
    assert cut_marks(g, [[18, 28, 182, 82]], gold).tolist() == [1, 1, 0, 0]
    assert cut_marks(g, [[18, 12, 182, 62]], gold).tolist() == [1, 0, 1, 0]
    assert cut_marks(g, [[18, 26, 182, 63]], gold).tolist() == [1, 1, 1, 0]
