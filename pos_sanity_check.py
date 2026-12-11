"""<family>/true_friends_words{suffix}.jsonl -> Stanza UPOS match of X, A in ..._pos.jsonl.
Usage: python pos_sanity_check.py [suffix]"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import stanza

from common import load_sentences

STANZA_CODE = {  # bos, mkd, ltz use hr, bg, de
    "pol": "pl", "ces": "cs", "slk": "sk", "hrv": "hr", "slv": "sl", "bos": "hr",
    "rus": "ru", "ukr": "uk", "bel": "be", "bul": "bg", "mkd": "bg", "srp": "sr",
    "eng": "en", "deu": "de", "nld": "nl", "afr": "af", "ltz": "de",
    "swe": "sv", "dan": "da", "nob": "nb", "isl": "is",
}

FLORES_CODE = {
    "pol": "pol_Latn", "ces": "ces_Latn", "slk": "slk_Latn", "hrv": "hrv_Latn",
    "slv": "slv_Latn", "bos": "bos_Latn", "rus": "rus_Cyrl", "ukr": "ukr_Cyrl",
    "bel": "bel_Cyrl", "bul": "bul_Cyrl", "mkd": "mkd_Cyrl", "srp": "srp_Cyrl",
    "eng": "eng_Latn", "deu": "deu_Latn", "nld": "nld_Latn", "afr": "afr_Latn",
    "ltz": "ltz_Latn", "swe": "swe_Latn", "dan": "dan_Latn", "nob": "nob_Latn",
    "isl": "isl_Latn",
}


def load_words_jsonl(family, suffix=""):
    with open(f"{family}/true_friends_words{suffix}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tag_sentence(nlp, text):
    doc = nlp(text)
    tags = {}
    for sent in doc.sentences:
        for w in sent.words:
            key = w.text.lower()
            if key not in tags:
                tags[key] = w.upos
    return tags


def main(suffix=""):
    all_triplets = {f: load_words_jsonl(f, suffix) for f in ("slavic", "germanic")}

    needed = defaultdict(set)
    for family, triplets in all_triplets.items():
        for t in triplets:
            needed[t["X_lang"]].add(t["sentence_id"])
            needed[t["A_lang"]].add(t["sentence_id"])

    sentences_by_lang = {lang: load_sentences(FLORES_CODE[lang]) for lang in needed}

    pipelines = {}  # keyed by Stanza code: proxies share one
    pos_cache = {}
    for lang, sids in needed.items():
        code = STANZA_CODE[lang]
        if code not in pipelines:
            print(f"Loading Stanza pipeline: {code}")
            pipelines[code] = stanza.Pipeline(lang=code, processors="tokenize,pos",
                                               use_gpu=False, verbose=False)
        nlp = pipelines[code]
        print(f"  tagging {len(sids)} sentences for {lang} (via {code})")
        for sid in sids:
            text = sentences_by_lang[lang].get(sid)
            if text is None:
                continue
            pos_cache[(lang, sid)] = tag_sentence(nlp, text)

    results = {}
    for family, triplets in all_triplets.items():
        annotated = []
        for t in triplets:
            tags_x = pos_cache.get((t["X_lang"], t["sentence_id"]))
            tags_a = pos_cache.get((t["A_lang"], t["sentence_id"]))
            pos_x = tags_x.get(t["X"].lower()) if tags_x else None
            pos_a = tags_a.get(t["A"].lower()) if tags_a else None
            if pos_x is None or pos_a is None:
                pos_match = None
            else:
                pos_match = (pos_x == pos_a)
            annotated.append({**t, "pos_x": pos_x, "pos_a": pos_a, "pos_match": pos_match})

        out_path = f"{family}/true_friends_words{suffix}_pos.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for t in annotated:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        print(f"Wrote {out_path}")
        results[family] = annotated

    for family, annotated in results.items():
        c = Counter(t["pos_match"] for t in annotated)
        n = len(annotated)
        print(f"\n--- {family}: pos_match distribution (n={n}) ---")
        print(f"  match     : {c[True]:5d}  ({c[True]/n:.1%})")
        print(f"  mismatch  : {c[False]:5d}  ({c[False]/n:.1%})")
        print(f"  unavailable: {c[None]:5d}  ({c[None]/n:.1%})")

        by_vtype = defaultdict(Counter)
        for t in annotated:
            by_vtype[t["variation_type"]][t["pos_match"]] += 1
        print("  by variation_type:")
        for vtype, cc in by_vtype.items():
            total = sum(cc.values())
            avail = cc[True] + cc[False]
            rate = cc[True] / avail if avail else float("nan")
            print(f"    {vtype:14s}: match_rate={rate:.1%} among tagged "
                  f"(match={cc[True]}, mismatch={cc[False]}, n/a={cc[None]}, total={total})")

    print("\n--- Sample mismatches (likely false positives) ---")
    for family, annotated in results.items():
        mismatches = [t for t in annotated if t["pos_match"] is False]
        print(f"\n{family} ({len(mismatches)} mismatches):")
        for t in mismatches[:8]:
            print(f"  {t['X_lang']}:'{t['X']}'[{t['pos_x']}] ~ {t['A_lang']}:'{t['A']}'[{t['pos_a']}]  "
                  f"(variation_type={t['variation_type']}, dist={t['norm_edit_distance']:.2f})")


if __name__ == "__main__":
    main(suffix=sys.argv[1] if len(sys.argv) > 1 else "")
