import csv
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "make_words_csv", Path(__file__).resolve().parents[1] / "scripts" / "make_words_csv.py")
mwc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mwc)


def _paths(ids):
    return {i: f"x/{i}.jpg" for i in ids}


def test_clean_texts_drops_conflicts_and_empty():
    text, conflict = mwc.clean_texts([("1_1_1_1", "কর"), ("1_1_1_1", "কর"),
                                      ("1_1_1_2", "এক"), ("1_1_1_2", "দুই"), ("1_1_1_3", "")])
    assert text == {"1_1_1_1": "কর"} and conflict == {"1_1_1_2"}


def test_build_rows_keeps_only_fully_matching_lines():
    text = {"1_1_1_1": "আমি", "1_1_1_2": "ভাত", "1_1_2_1": "খাই"}
    words = _paths(["1_1_1_1", "1_1_1_2", "1_1_2_1", "1_1_2_2"])   # line 1_1_2: 2 images, 1 text
    rows, info = mwc.build_rows(text, words, {"1_1_1": 2, "1_1_2": 2}, {"BNHTRD_1": "train"})
    assert [r["word_text"] for r in rows] == ["আমি", "ভাত"]
    assert rows[0]["split"] == "train" and rows[0]["line_idx"] == 1 and rows[1]["word_idx"] == 2
    assert info["good_lines"] == 1 and info["lines"] == 2


def test_build_rows_excludes_writer_84_and_sets_flags():
    text = {"84_1_1_1": "x", "2_1_1_1": "40", "2_1_1_2": "YouTube"}
    rows, _ = mwc.build_rows(text, _paths(text), {"84_1_1": 1, "2_1_1": 2}, {"BNHTRD_2": "val"})
    assert [r["writer_id"] for r in rows] == ["BNHTRD_2", "BNHTRD_2"]
    assert rows[0]["flags"] == "ascii_digit" and rows[1]["flags"] == "latin"


def test_suspect_writer_flag_and_unknown_split():
    text = {"3_1_1_1": "ক", "3_1_2_1": "খ", "3_1_3_1": "গ"}
    words = _paths(["3_1_1_1", "3_1_2_1", "3_1_2_2", "3_1_3_1", "3_1_3_2"])   # 2 bad lines
    rows, info = mwc.build_rows(text, words, {"3_1_1": 1, "3_1_2": 2, "3_1_3": 2}, {}, suspect_min=2)
    assert len(rows) == 1 and rows[0]["flags"] == "suspect_writer" and rows[0]["split"] == "?"
    assert info["suspect_writers"] == ["3"]


def test_write_csv_roundtrip(tmp_path):
    out = tmp_path / "w.csv"
    mwc.write_csv([{f: "" for f in mwc.FIELDS} | {"word_text": "আমি"}], out)
    with open(out, encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert back[0]["word_text"] == "আমি" and list(back[0]) == mwc.FIELDS
