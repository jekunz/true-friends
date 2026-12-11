"""FLORES+ -> uncapped word-level pool <family>/true_friends_words_full.jsonl.
Usage: python build_full_dataset.py <slavic|germanic>"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all_sentences, build_word_level_pairs, make_word_triplets, write_jsonl

if __name__ == "__main__":
    family = sys.argv[1]
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), family))
    sys.path.insert(0, ".")
    from build_benchmark import LANGS, PAIRS, to_latin  # noqa: E402

    sentences = load_all_sentences(LANGS)
    pairs = build_word_level_pairs(sentences, LANGS, PAIRS, to_latin, max_unique_per_pair=10**9)
    triplets = make_word_triplets(pairs, sentences, to_latin)
    write_jsonl(triplets, "true_friends_words_full.jsonl")
