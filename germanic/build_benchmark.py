"""Germanic config -> true_friends_sentences.jsonl (+ legacy true_friends_words.jsonl) here.
Usage: python build_benchmark.py"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import run_family, strip_diacritics  # noqa: E402

LANGS = {
    "eng": "eng_Latn",  # West
    "deu": "deu_Latn",
    "nld": "nld_Latn",
    "afr": "afr_Latn",
    "ltz": "ltz_Latn",
    "swe": "swe_Latn",  # North
    "dan": "dan_Latn",
    "nob": "nob_Latn",
    "isl": "isl_Latn",
}

PAIRS = [
    # same branch: West
    ("deu", "nld"), ("deu", "afr"), ("deu", "ltz"),
    ("nld", "afr"), ("nld", "ltz"), ("afr", "ltz"),
    # same branch: North
    ("swe", "dan"), ("swe", "nob"), ("swe", "isl"),
    ("dan", "nob"), ("dan", "isl"), ("nob", "isl"),
    # cross-branch
    ("eng", "deu"), ("eng", "nld"), ("eng", "swe"), ("eng", "dan"),
    ("deu", "swe"), ("deu", "dan"), ("nld", "swe"), ("afr", "dan"),
]

# Latin letters that NFKD does not decompose.
LATIN_SPECIAL = {
    "æ": "ae", "Æ": "Ae", "ø": "o", "Ø": "O",
    "þ": "th", "Þ": "Th", "ð": "d", "Ð": "D", "ß": "ss",
}


def to_latin(word: str) -> str:
    return strip_diacritics(word.lower(), LATIN_SPECIAL)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_family(LANGS, PAIRS, to_latin)
