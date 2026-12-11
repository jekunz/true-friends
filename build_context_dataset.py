"""Powered dataset -> X/A/B with sentence contexts and spans, <family>/true_friends_words_context.jsonl.
Usage: python3 build_context_dataset.py"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict

from build_powered_dataset import MIN_DISTRACTOR_DIST, load_family_config
from common import MIN_WORD_LEN, WORD_RE, load_all_sentences, norm_edit_distance

FAMILIES = ("slavic", "germanic")
SEED = 0


def find_span(sentence, word):
    for m in WORD_RE.finditer(sentence):
        if m.group() == word:
            return [m.start(), m.end()]
    return None


def romanize_span(context, span, translit):
    """-> (romanized context, span in it)."""
    pre, word, post = context[:span[0]], context[span[0]:span[1]], context[span[1]:]
    pre, word, post = translit(pre), translit(word), translit(post)
    return pre + word + post, [len(pre), len(pre) + len(word)]


def build(family, rng):
    rows = [json.loads(line) for line in open(f"{family}/true_friends_words_powered.jsonl", encoding="utf-8")]
    langs, to_latin = load_family_config(family)
    sents = load_all_sentences({l: langs[l] for l in {r[k] for r in rows for k in ("X_lang", "A_lang", "B_lang")}})

    occurrences = defaultdict(list)   # (lang, word) -> sentence ids
    for lang, by_id in sents.items():
        for sid, text in by_id.items():
            for w in set(WORD_RE.findall(text)):
                occurrences[(lang, w)].append(sid)

    out, stats = [], Counter()
    for r in rows:
        sid = r["sentence_id"]
        x_ctx, a_ctx = sents[r["X_lang"]][sid], sents[r["A_lang"]][sid]
        x_span, a_span = find_span(x_ctx, r["X"]), find_span(a_ctx, r["A"])
        if x_span is None or a_span is None:
            stats["dropped: X or A not in its sentence"] += 1
            continue

        b_ids = sorted(occurrences[(r["B_lang"], r["B"])])
        other = [s for s in b_ids if s != sid]
        b_sid = rng.choice(other) if other else sid
        stats["B context is the parallel sentence (no other occurrence)"] += not other
        b_ctx = sents[r["B_lang"]][b_sid]

        a_lat = to_latin(r["A"])
        cands = [m for m in WORD_RE.finditer(a_ctx)
                 if len(m.group()) >= MIN_WORD_LEN and m.group().lower() != r["A"].lower()
                 and norm_edit_distance(to_latin(m.group()), a_lat) > MIN_DISTRACTOR_DIST]
        same_case = [m for m in cands if m.group()[0].isupper() == r["A"][0].isupper()]
        cands = same_case or cands
        if cands:
            best = min(abs(len(m.group()) - len(r["A"])) for m in cands)
            m = rng.choice([m for m in cands if abs(len(m.group()) - len(r["A"])) == best])
            insent = {"B_insent": m.group(), "B_insent_span": [m.start(), m.end()],
                      "B_insent_len_diff": len(m.group()) - len(r["A"]),
                      "B_insent_case_match": bool(same_case)}
            stats["B_insent: exact length"] += best == 0
            stats["B_insent: length within 1"] += best <= 1
        else:
            insent = {"B_insent": None, "B_insent_span": None, "B_insent_len_diff": None,
                      "B_insent_case_match": None}
            stats["B_insent: none"] += 1

        out.append({**r, "X_context": x_ctx, "X_span": x_span, "A_context": a_ctx, "A_span": a_span,
                    "B_context": b_ctx, "B_span": find_span(b_ctx, r["B"]), "B_sentence_id": b_sid, **insent})

    with open(f"{family}/true_friends_words_context.jsonl", "w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"=== {family}: {len(out):,} of {len(rows):,} triplets written ===")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v:,} ({v / len(rows):.1%})")
    return out


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)
    for family in FAMILIES:
        build(family, rng)
