"""<family>/true_friends_words_full_pos.jsonl -> <family>/true_friends_words_powered.jsonl.
Usage: python3 build_powered_dataset.py"""
from __future__ import annotations

import importlib.util
import json
import os
import random
from collections import Counter, defaultdict

from common import extract_words, load_all_sentences, norm_edit_distance

FAMILIES = ("slavic", "germanic")
PER_PAIR = 2000
# 80% power (McNemar); smaller pairs are kept but reported
MIN_PER_PAIR = 1400
MIN_PER_SUBSET = 12000
SEED = 0
MATCH_CASE = True
MIN_DISTRACTOR_DIST = 0.6   # as in common.make_word_triplets


def script_category(t):
    return "cross_script" if t["variation_type"] == "cross_script" else "same_script"


def load_family_config(family):
    spec = importlib.util.spec_from_file_location(f"{family}_cfg", f"{family}/build_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LANGS, mod.to_latin


def resample_distractors(pool, langs, to_latin, rng):
    """Re-sample B matched to A's length and case; drops items without one."""
    needed = {t["A_lang"] for t in pool}
    sentences = load_all_sentences({l: langs[l] for l in needed})
    buckets = {}
    for lang, sents in sentences.items():
        for w in sorted({w for text in sents.values() for w in extract_words(text)}):
            key = (lang, len(w), w[0].isupper() if MATCH_CASE else None)
            buckets.setdefault(key, []).append((w, to_latin(w)))

    kept = []
    for t in pool:
        a = t["A"]
        key = (t["A_lang"], len(a), a[0].isupper() if MATCH_CASE else None)
        a_lat = to_latin(a)
        b = sample_valid(buckets.get(key, []), lambda w, lat: w != a and norm_edit_distance(lat, a_lat) > MIN_DISTRACTOR_DIST, rng)
        if b is not None:
            kept.append({**t, "B": b})
    return kept


def sample_valid(bucket, ok, rng, tries=50):
    """Uniform draw from valid members; exhaustive filter after `tries` rejections."""
    if not bucket:
        return None
    for _ in range(tries):
        w, lat = rng.choice(bucket)
        if ok(w, lat):
            return w
    valid = [w for w, lat in bucket if ok(w, lat)]
    return rng.choice(valid) if valid else None


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)

    for family in FAMILIES:
        with open(f"{family}/true_friends_words_full_pos.jsonl", encoding="utf-8") as f:
            pool = [json.loads(line) for line in f]
        pool = [t for t in pool if t["pos_match"] is True]
        n_before = len(pool)
        langs, to_latin = load_family_config(family)
        pool = resample_distractors(pool, langs, to_latin, rng)
        print(f"{family}: {n_before - len(pool):,} of {n_before:,} items discarded (no matching distractor)")

        by_pair = defaultdict(list)
        for t in pool:
            by_pair[(t["X_lang"], t["A_lang"])].append(t)

        out, dropped = [], []
        for pair in sorted(by_pair):
            items = by_pair[pair]
            if len(items) < MIN_PER_PAIR:
                dropped.append((pair, len(items)))
            for t in rng.sample(items, min(PER_PAIR, len(items))):
                out.append({**t, "script_category": script_category(t)})

        with open(f"{family}/true_friends_words_powered.jsonl", "w", encoding="utf-8") as f:
            for t in out:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

        subsets = Counter(t["script_category"] for t in out)
        n_pairs = Counter(script_category(by_pair[p][0]) for p in {(t["X_lang"], t["A_lang"]) for t in out})
        print(f"=== {family}: {len(out):,} triplets, {sum(n_pairs.values())} pairs ===")
        for cat, n in sorted(subsets.items()):
            flag = "" if n >= MIN_PER_SUBSET else f"  ** below {MIN_PER_SUBSET:,} **"
            print(f"  {cat:12s}: {n:>6,} ({n_pairs[cat]} pairs){flag}")
        for pair, n in dropped:
            print(f"  underpowered {pair[0]}-{pair[1]}: only {n:,} POS-verified triplets (< {MIN_PER_PAIR:,})")
