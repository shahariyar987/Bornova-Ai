from bornova.splits import assign_splits, sentence_leaks, writer_overlap


def test_each_writer_gets_one_split_and_all_splits_used():
    writers = [f"W{i}" for i in range(25)]
    split = assign_splits(writers, val=0.2, test=0.2, seed=1)
    assert set(split) == set(writers)
    assert set(split.values()) == {"train", "val", "test"}


def test_same_seed_same_split():
    writers = [f"W{i}" for i in range(25)]
    assert assign_splits(writers, seed=7) == assign_splits(list(reversed(writers)), seed=7)


def test_writer_overlap_detected():
    rows = [{"writer_id": "W1", "split": "train"}, {"writer_id": "W1", "split": "test"},
            {"writer_id": "W2", "split": "val"}]
    assert writer_overlap(rows) == {"W1": {"train", "test"}}


def test_sentence_leak_detected_after_normalization():
    assert sentence_leaks(["আমি  ভাত খাই।"], ["আমি ভাত খাই।", "অন্য বাক্য"]) == {"আমি ভাত খাই।"}
