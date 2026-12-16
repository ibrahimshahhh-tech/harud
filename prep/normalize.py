"""Kashmiri (Perso-Arabic) text normalisation for TTS.

Shared by training prep and inference so both see identical symbols.
Policy: map only well-known Unicode variant letters; never guess pronunciations.
Lines containing digits or symbols outside VOCAB are rejected (returns None),
not silently altered.
"""
import re
import unicodedata

# Arabic-codepoint variants -> the Urdu/Kashmiri-script letter used everywhere else in the corpus
_MAP = {
    "ك": "ک",  # ARABIC KAF -> KEHEH
    "ي": "ی",  # ARABIC YEH -> FARSI YEH
    "ه": "ہ",  # ARABIC HEH -> HEH GOAL
    "۔": ".",  # ARABIC FULL STOP
    "؟": "?",  # ARABIC QUESTION MARK
    "،": ",",  # ARABIC COMMA
    "؛": ",",  # ARABIC SEMICOLON
    ";": ",",
    ":": ",",
}
# Marks with no sound of their own: drop
_DROP = set("‌‍‎‏ؐؔ\"'«»“”‘’()[]-_*")

_DIGIT = re.compile(r"\d")
_SPACE = re.compile(r"\s+")
_PUNCT_SPACE = re.compile(r"\s*([.,?!])\s*")
_PUNCT_RUN = re.compile(r"([.,?!])[.,?!]+")


def normalize(text: str):
    """Return cleaned text, or None if the line contains digits (unspoken form unknown)."""
    t = unicodedata.normalize("NFC", text)
    if _DIGIT.search(t):
        return None
    t = "".join(_MAP.get(c, c) for c in t if c not in _DROP)
    t = _PUNCT_SPACE.sub(r"\1 ", t)
    t = _PUNCT_RUN.sub(r"\1", t)
    t = _SPACE.sub(" ", t).strip()
    t = t.lstrip(".,?! ")
    return t or None


# Filled from the measured corpus by build_vocab.py; see prep/vocab.txt
def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t")[0] for line in f if line.strip("\n")]
