"""Shared text normalization utilities."""

import unicodedata


def normalize(text: str) -> str:
    """Return NFC-normalized text with whitespace trimmed and collapsed."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return " ".join(unicodedata.normalize("NFC", text).split())
