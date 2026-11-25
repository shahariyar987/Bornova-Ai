"""Text and classification evaluation metrics."""

from collections.abc import Sequence

from bornova.text import normalize


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, start=1):
        current = [row]
        for column, actual in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Return character error rate for a reference and hypothesis."""
    reference = normalize(reference)
    hypothesis = normalize(hypothesis)
    return _edit_distance(reference, hypothesis) / max(len(reference), 1)


def wer(reference: str, hypothesis: str) -> float:
    """Return word error rate for a reference and hypothesis."""
    reference_words = normalize(reference).split()
    hypothesis_words = normalize(hypothesis).split()
    return _edit_distance(reference_words, hypothesis_words) / max(
        len(reference_words), 1
    )


def _accuracy(references: Sequence[str], predictions: Sequence[str]) -> float:
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have equal lengths")
    if not references:
        return 0.0
    return sum(
        normalize(reference) == normalize(prediction)
        for reference, prediction in zip(references, predictions)
    ) / len(references)


def sense_acc(references: Sequence[str], predictions: Sequence[str]) -> float:
    """Return exact-match accuracy for sense labels."""
    return _accuracy(references, predictions)


def ipa_acc(references: Sequence[str], predictions: Sequence[str]) -> float:
    """Return exact-match accuracy for IPA transcriptions."""
    return _accuracy(references, predictions)
