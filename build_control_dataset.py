"""Powered dataset -> non-word surface-similarity control <family>/true_friends_words_control.jsonl.
Usage: python3 build_control_dataset.py"""
from __future__ import annotations

import json
import os
import random
import unicodedata
from collections import Counter, defaultdict

from build_powered_dataset import MIN_DISTRACTOR_DIST, load_family_config
from common import extract_words, load_all_sentences, norm_edit_distance

FAMILIES = ("slavic", "germanic")
N_CANDIDATES = 200
N_B_SOURCES = 40
TOLERANCE = 0.05          # |achieved - target| counted as matched
SEED = 0
TITLES = os.path.join("wikititles", "cache", "titles.tsv")
VOWELS = set("aeiouy")


def is_vowel(ch, to_latin):
    return any(c in VOWELS for c in to_latin(ch))


def script(ch):
    return unicodedata.name(ch, "UNKNOWN").split(" ")[0]


def word_script(word):
    scripts = {script(ch) for ch in word if ch.isalpha()}
    return scripts.pop() if len(scripts) == 1 else "MIXED"


def corrupt(word, n_edits, letters, to_latin, rng):
    """n_edits vowel/consonant-preserving edits; keeps first-letter case."""
    chars = list(word)
    base_script = Counter(script(ch) for ch in word if ch.isalpha()).most_common(1)[0][0]
    for _ in range(n_edits):
        op = rng.choice(("sub", "sub", "ins", "del")) if len(chars) > 3 else rng.choice(("sub", "ins"))
        i = rng.randrange(len(chars))
        if op == "del":
            del chars[i]
            continue
        ref = chars[i]
        # non-letters become consonants of the word's main script
        scr = script(ref) if ref.isalpha() else base_script
        vow = is_vowel(ref.lower(), to_latin) if ref.isalpha() else False
        pool = letters.get((scr, vow)) or letters.get((scr, not vow)) or letters[(base_script, False)]
        new = rng.choices(pool[0], weights=pool[1])[0]
        if op == "sub":
            chars[i] = new
        else:
            chars.insert(i, new)
    out = "".join(chars).lower()
    return out[:1].upper() + out[1:] if word[:1].isupper() else out


def letter_pools(words, to_latin):
    """(script, is_vowel) -> (letters, weights)."""
    counts = Counter(ch for w in words for ch in w.lower() if ch.isalpha())
    pools = defaultdict(lambda: ([], []))
    for ch, n in counts.items():
        key = (script(ch), is_vowel(ch, to_latin))
        pools[key][0].append(ch)
        pools[key][1].append(n)
    return dict(pools)


def load_title_words(langs):
    words = defaultdict(set)
    if not os.path.exists(TITLES):
        print(f"  (no {TITLES}; non-word check uses FLORES vocabulary only)")
        return words
    with open(TITLES, encoding="utf-8") as f:
        for line in f:
            _, lang, title = line.rstrip("\n").split("\t")
            if lang in langs:
                words[lang].update(w.lower() for w in title.replace("-", " ").split(" "))
    return words


def build(family, rng):
    langs, to_latin = load_family_config(family)
    with open(f"{family}/true_friends_words_powered.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    if os.environ.get("CONTROL_SAMPLE"):
        items = random.Random(SEED).sample(items, int(os.environ["CONTROL_SAMPLE"]))
    x_langs = sorted({t["X_lang"] for t in items})
    sentences = load_all_sentences({l: langs[l] for l in x_langs})
    flores_words = {l: {w for s in sentences[l].values() for w in extract_words(s)} for l in x_langs}
    title_words = load_title_words(set(x_langs))
    existing = {l: {w.lower() for w in flores_words[l]} | title_words[l] for l in x_langs}
    pools = {l: letter_pools(flores_words[l], to_latin) for l in x_langs}
    def best_corruption(word, target, required_len=None, stop_within=0.0):
        w_lat = to_latin(word)
        k0 = max(1, round(target * len(w_lat)))
        best = None
        for _ in range(N_CANDIDATES):
            n_edits = max(1, k0 + rng.choice((-1, 0, 0, 0, 1)))
            cand = corrupt(word, n_edits, pools[lang], to_latin, rng)
            if (cand.lower() == word.lower() or cand.lower() in existing[lang] or len(cand) < 3
                    or (required_len is not None and len(cand) != required_len)):
                continue
            d = norm_edit_distance(to_latin(cand), w_lat)
            if d == 0:
                continue
            if best is None or abs(d - target) < abs(best[1] - target):
                best = (cand, d, n_edits)
                if abs(d - target) <= stop_within + 1e-9:
                    break
        return best

    sources = defaultdict(list)   # (lang, script, is_upper) -> words
    for t in items:
        sources[(t["X_lang"], word_script(t["X"]), t["X"][0].isupper())].append(t["X"])
    fallback = defaultdict(list)
    for l in x_langs:
        for w in sorted(flores_words[l]):
            fallback[(l, word_script(w), w[0].isupper())].append(w)

    out, n_no_candidate, n_no_distractor = [], 0, 0
    n_digits = sum(any(ch.isdigit() for ch in t["X"]) for t in items)
    items = [t for t in items if not any(ch.isdigit() for ch in t["X"])]
    for t in items:
        x, target, lang = t["X"], t["norm_edit_distance"], t["X_lang"]
        x_lat = to_latin(x)
        best = best_corruption(x, target)
        if best is None:
            n_no_candidate += 1
            continue
        a, d, n_edits = best
        a_lat = to_latin(a)
        b_best = None
        key = (lang, word_script(x), x[0].isupper())
        for pool in (sources[key], fallback[key]):
            if not pool:
                continue
            near = [y for y in pool if abs(len(y) - len(a)) <= 2] or pool
            for _ in range(N_B_SOURCES):
                y = rng.choice(near)
                if y.lower() == x.lower() or norm_edit_distance(to_latin(y), x_lat) <= MIN_DISTRACTOR_DIST:
                    continue
                cand = best_corruption(y, target, required_len=len(a), stop_within=TOLERANCE)
                if cand is None or norm_edit_distance(to_latin(cand[0]), a_lat) <= MIN_DISTRACTOR_DIST \
                        or cand[0].lower() == a.lower():
                    continue
                if b_best is None or abs(cand[1] - target) < abs(b_best[1][1] - target):
                    b_best = (y, cand)
                    if abs(cand[1] - target) <= TOLERANCE:
                        break
            if b_best is not None:
                break
        if b_best is None:
            n_no_distractor += 1
            continue
        y, (b, d_b, _) = b_best
        out.append({"X": x, "A": a, "B": b, "X_lang": lang, "A_lang": lang, "B_lang": lang,
                    "script_category": t["script_category"], "norm_edit_distance": target,
                    "control_edit_distance": d, "B_source": y, "B_edit_distance": d_b, "n_edits": n_edits,
                    "distance_matched": abs(d - target) <= TOLERANCE and abs(d_b - target) <= TOLERANCE,
                    "original_A": t["A"], "original_A_lang": t["A_lang"]})

    path = f"{family}/true_friends_words_control.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    diffs = [abs(t["control_edit_distance"] - t["norm_edit_distance"]) for t in out]
    diffs_b = [abs(t["B_edit_distance"] - t["norm_edit_distance"]) for t in out]
    print(f"=== {family}: {len(out):,} control triplets -> {path} "
          f"({n_digits} skipped for digits, {n_no_candidate} without a valid corruption, "
          f"{n_no_distractor} without a distractor)")
    print(f"  distance matched within {TOLERANCE}: {sum(t['distance_matched'] for t in out) / len(out):.1%}; "
          f"mean |achieved - target| A = {sum(diffs) / len(diffs):.3f}, B = {sum(diffs_b) / len(diffs_b):.3f}")
    for cat in sorted({t["script_category"] for t in out}):
        sub = [t for t in out if t["script_category"] == cat]
        print(f"  {cat:12s}: {len(sub):,} triplets, matched {sum(t['distance_matched'] for t in sub) / len(sub):.1%}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)
    for family in FAMILIES:
        build(family, rng)
