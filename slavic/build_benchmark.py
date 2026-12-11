"""Slavic config -> true_friends_sentences.jsonl (+ legacy true_friends_words.jsonl) here.
Usage: python build_benchmark.py"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import run_family, strip_diacritics  # noqa: E402

LANGS = {
    "pol": "pol_Latn",  # West
    "ces": "ces_Latn",
    "slk": "slk_Latn",
    "hrv": "hrv_Latn",  # South
    "slv": "slv_Latn",
    "bos": "bos_Latn",
    "rus": "rus_Cyrl",  # East
    "ukr": "ukr_Cyrl",
    "bel": "bel_Cyrl",
    "bul": "bul_Cyrl",  # South
    "mkd": "mkd_Cyrl",
    "srp": "srp_Cyrl",
}

PAIRS = [
    # same-script, same-branch
    ("pol", "ces"), ("pol", "slk"), ("ces", "slk"),
    ("hrv", "slv"), ("hrv", "bos"), ("slv", "bos"),
    ("rus", "ukr"), ("rus", "bel"), ("ukr", "bel"),
    ("bul", "mkd"), ("bul", "srp"), ("mkd", "srp"),
    # same-script, cross-branch
    ("pol", "hrv"), ("pol", "slv"), ("ces", "hrv"),
    ("rus", "bul"), ("rus", "srp"), ("ukr", "bul"),
    # cross-script
    ("pol", "rus"), ("pol", "ukr"), ("ces", "rus"),
    ("hrv", "bul"), ("hrv", "srp"), ("slk", "bul"),
    ("bos", "mkd"), ("slv", "srp"),
]

# approximate; only for edit-distance screening
CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "je",
    "ё": "jo", "ж": "z", "з": "z", "и": "i", "і": "i", "ї": "ji", "й": "j", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ц": "c", "ч": "c", "ш": "s", "щ": "sc", "ъ": "a",
    "ы": "y", "ь": "", "э": "e", "ю": "ju", "я": "ja", "ў": "u",
    "ђ": "dj", "ћ": "c", "џ": "dz", "љ": "lj", "њ": "nj",
    "ѓ": "gj", "ќ": "kj", "ѕ": "dz",
}
LATIN_SPECIAL = {"ł": "l", "Ł": "L", "đ": "d", "Đ": "D"}


def to_latin(word: str) -> str:
    out = [CYR2LAT.get(ch, ch) for ch in word.lower()]
    return strip_diacritics("".join(out), LATIN_SPECIAL)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_family(LANGS, PAIRS, to_latin)
