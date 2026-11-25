import unittest

from bornova.metrics import cer, ipa_acc, sense_acc, wer
from bornova.text import normalize


class NormalizeTests(unittest.TestCase):
    def test_normalize_applies_nfc_and_collapses_whitespace(self):
        self.assertEqual(normalize("  Cafe\u0301\t\nword  "), "Café word")

    def test_normalize_preserves_internal_joiners(self):
        self.assertEqual(normalize("ক্\u200dষ"), "ক্\u200dষ")

    def test_normalize_requires_a_string(self):
        with self.assertRaises(TypeError):
            normalize(None)


class MetricTests(unittest.TestCase):
    def test_cer_and_wer_normalize_text(self):
        self.assertEqual(cer("Cafe\u0301", "Café"), 0.0)
        self.assertEqual(wer("one  two", "one three"), 0.5)

    def test_empty_reference_counts_insertions(self):
        self.assertEqual(cer("", "abc"), 3.0)
        self.assertEqual(wer("", "word"), 1.0)

    def test_accuracy_metrics_compare_all_aligned_items(self):
        self.assertEqual(sense_acc(["noun", "verb"], ["noun", " verb "]), 1.0)
        self.assertEqual(sense_acc(["noun", "verb"], ["noun", "noun"]), 0.5)
        self.assertEqual(ipa_acc(["kʰ", "a"], ["kʰ", "a"]), 1.0)

    def test_accuracy_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            sense_acc(["noun"], [])

    def test_accuracy_is_zero_for_empty_inputs(self):
        self.assertEqual(ipa_acc([], []), 0.0)


if __name__ == "__main__":
    unittest.main()
