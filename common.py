"""Shared pipeline: FLORES+ dev+devtest -> word/sentence true-friend ABX triplets."""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from datasets import load_dataset

SPLITS = ("dev", "devtest")
WORD_RE = re.compile(r"\w+", re.UNICODE)
MIN_WORD_LEN = 4  # proxy for content words


def strip_diacritics(word: str, latin_special: dict[str, str] | None = None) -> str:
    """`latin_special` maps letters NFKD can't decompose (e.g. ł, ß)."""
    if latin_special:
        word = "".join(latin_special.get(ch, ch) for ch in word)
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def norm_edit_distance(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    return levenshtein(a, b) / max(len(a), len(b))


def variation_type(word_a: str, word_b: str, same_script: bool, to_latin) -> str:
    if not same_script:
        return "cross_script"
    la, lb = to_latin(word_a), to_latin(word_b)
    if la == lb:
        return "diacritic"
    common_prefix = 0
    for ca, cb in zip(la, lb):
        if ca != cb:
            break
        common_prefix += 1
    if common_prefix >= 0.6 * min(len(la), len(lb)) and common_prefix >= 3:
        return "morphological"
    return "other"


@dataclass
class TrueFriendPair:
    sentence_id: str
    lang_a: str
    lang_b: str
    word_a: str
    word_b: str
    norm_edit_distance: float
    variation_type: str


def load_sentences(flores_code: str) -> dict[str, str]:
    """Ids are prefixed with the split (unique only within a split)."""
    out = {}
    for split in SPLITS:
        ds = load_dataset("openlanguagedata/flores_plus", flores_code, split=split)
        for row in ds:
            out[f"{split}-{row['id']}"] = row["text"]
    return out


def load_all_sentences(langs: dict[str, str]) -> dict[str, dict[str, str]]:
    print(f"Loading {len(langs)} languages x {len(SPLITS)} splits...")
    return {code: load_sentences(flores) for code, flores in langs.items()}


def extract_words(sentence: str) -> list[str]:
    return [w for w in WORD_RE.findall(sentence) if len(w) >= MIN_WORD_LEN]


def greedy_align_candidates(
    words_a: list[str], words_b: list[str], same_script: bool, to_latin,
    lo: float = 0.08, hi: float = 0.45,
) -> list[tuple[str, str, float]]:
    """Mutually-nearest matches by romanized distance in [lo, hi]; lo is same-script only."""
    effective_lo = lo if same_script else 0.0
    key_cache_a = {wa: to_latin(wa) for wa in words_a}
    key_cache_b = {wb: to_latin(wb) for wb in words_b}

    best_b_for_a, best_a_for_b = {}, {}
    for wa, ka in key_cache_a.items():
        scored = sorted((norm_edit_distance(ka, kb), wb) for wb, kb in key_cache_b.items())
        if scored:
            best_b_for_a[wa] = scored[0]
    for wb, kb in key_cache_b.items():
        scored = sorted((norm_edit_distance(ka, kb), wa) for wa, ka in key_cache_a.items())
        if scored:
            best_a_for_b[wb] = scored[0]

    out = []
    for wa, (dist, wb) in best_b_for_a.items():
        _, back_wa = best_a_for_b.get(wb, (None, None))
        if back_wa != wa:
            continue
        if wa.lower() == wb.lower():
            continue
        if effective_lo <= dist <= hi:
            out.append((wa, wb, dist))
    return out


def build_word_level_pairs(
    sentences: dict, langs: dict[str, str], pairs: list[tuple[str, str]], to_latin,
    max_unique_per_pair: int = 300, seed: int = 0,
) -> list[TrueFriendPair]:
    random.seed(seed)
    all_pairs: list[TrueFriendPair] = []

    for lang_a, lang_b in pairs:
        same_script = langs[lang_a].split("_")[1] == langs[lang_b].split("_")[1]
        sa, sb = sentences[lang_a], sentences[lang_b]
        shared_ids = sorted(set(sa) & set(sb))
        seen: dict[tuple[str, str], TrueFriendPair] = {}
        for sid in shared_ids:
            wa_list, wb_list = extract_words(sa[sid]), extract_words(sb[sid])
            if not wa_list or not wb_list:
                continue
            for wa, wb, dist in greedy_align_candidates(wa_list, wb_list, same_script, to_latin):
                key = (wa.lower(), wb.lower())
                if key in seen:
                    continue
                vtype = variation_type(wa, wb, same_script, to_latin)
                seen[key] = TrueFriendPair(sid, lang_a, lang_b, wa, wb, dist, vtype)

        found = list(seen.values())
        random.shuffle(found)
        kept = found[:max_unique_per_pair]
        all_pairs.extend(kept)
        print(f"  {lang_a}-{lang_b}: {len(found)} unique cognate pairs found, kept {len(kept)}")

    return all_pairs


def make_word_triplets(
    pairs: list[TrueFriendPair], sentences: dict, to_latin, seed: int = 0,
) -> list[dict]:
    random.seed(seed)
    pools_by_lang: dict[str, dict[int, list[tuple[str, str]]]] = {}
    for lang, sents in sentences.items():
        words = {w for text in sents.values() for w in extract_words(text)}
        buckets: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for w in words:
            buckets[len(w)].append((w, to_latin(w)))
        pools_by_lang[lang] = buckets

    triplets = []
    for p in pairs:
        target_len, target_lat = len(p.word_b), to_latin(p.word_b)
        buckets = pools_by_lang[p.lang_b]
        candidates = [
            w for length in (target_len - 1, target_len, target_len + 1)
            for w, lat in buckets.get(length, [])
            if norm_edit_distance(lat, target_lat) > 0.6
        ]
        if not candidates:
            continue
        distractor = random.choice(candidates)
        triplets.append({
            "X": p.word_a, "A": p.word_b, "B": distractor,
            "X_lang": p.lang_a, "A_lang": p.lang_b, "B_lang": p.lang_b,
            "variation_type": p.variation_type,
            "norm_edit_distance": p.norm_edit_distance,
            "sentence_id": p.sentence_id,
        })
    return triplets


def make_sentence_triplets(
    sentences: dict, langs: dict[str, str], pairs: list[tuple[str, str]], to_latin,
    max_per_pair: int = 200, word_count_tolerance: int = 3, seed: int = 0,
) -> list[dict]:
    """cognate_density: fraction of X's content words matched in A."""
    random.seed(seed)
    triplets = []

    for lang_a, lang_b in pairs:
        same_script = langs[lang_a].split("_")[1] == langs[lang_b].split("_")[1]
        sa, sb = sentences[lang_a], sentences[lang_b]
        shared_ids = sorted(set(sa) & set(sb))
        ids_by_wordcount = defaultdict(list)
        for sid in shared_ids:
            ids_by_wordcount[len(extract_words(sb[sid]))].append(sid)

        candidate_ids = list(shared_ids)
        random.shuffle(candidate_ids)
        kept = 0
        for sid in candidate_ids:
            if kept >= max_per_pair:
                break
            text_a, text_b_true = sa[sid], sb[sid]
            words_a, words_b_true = extract_words(text_a), extract_words(text_b_true)
            if not words_a or not words_b_true:
                continue

            # length-matched distractor so length alone can't solve it
            n = len(words_b_true)
            pool = [
                s for wc in range(n - word_count_tolerance, n + word_count_tolerance + 1)
                for s in ids_by_wordcount.get(wc, []) if s != sid
            ]
            if not pool:
                continue
            distractor_id = random.choice(pool)
            text_b_distractor = sb[distractor_id]

            matches = greedy_align_candidates(words_a, words_b_true, same_script, to_latin)
            vtype_counts = Counter(
                variation_type(wa, wb, same_script, to_latin) for wa, wb, _ in matches
            )
            cognate_density = len(matches) / max(len(words_a), 1)

            triplets.append({
                "X": text_a, "A": text_b_true, "B": text_b_distractor,
                "X_lang": lang_a, "A_lang": lang_b, "B_lang": lang_b,
                "sentence_id": sid, "distractor_sentence_id": distractor_id,
                "cognate_density": cognate_density,
                "num_cognate_words": len(matches),
                "num_content_words": len(words_a),
                "variation_type_counts": dict(vtype_counts),
            })
            kept += 1
        print(f"  {lang_a}-{lang_b}: kept {kept} sentence pairs "
              f"(mean cognate density={sum(t['cognate_density'] for t in triplets[-kept:]) / max(kept, 1):.2f})")

    return triplets


def tokenizer_overlap_diagnostic(
    triplets: list[dict], tokenizer_name: str = "xlm-roberta-base", group_key: str = "variation_type",
):
    """Jaccard overlap of X and A subword token sets."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)

    def token_set(text):
        return set(tok.tokenize(text))

    by_group = defaultdict(list)
    for t in triplets:
        ta, tb = token_set(t["X"]), token_set(t["A"])
        jaccard = len(ta & tb) / len(ta | tb) if (ta | tb) else 1.0
        t["tokenizer_jaccard"] = jaccard
        group = t.get(group_key, "all")
        by_group[group].append(jaccard)

    print(f"\n--- Tokenizer overlap diagnostic ({tokenizer_name}) ---")
    for group, scores in by_group.items():
        zero_overlap = sum(1 for s in scores if s == 0.0) / len(scores)
        print(f"  {str(group):14s}: mean Jaccard={sum(scores)/len(scores):.3f}  "
              f"%zero-overlap={zero_overlap:.0%}  (n={len(scores)})")
    return triplets


class SubwordEmbedder:
    """Mean-pooled subword embeddings."""

    def __init__(self, model_name: str = "xlm-roberta-base", device=None):
        import torch
        from transformers import AutoTokenizer, AutoModel

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def get_embeddings_batch(self, texts: list[str], layer: int = -1):
        import numpy as np

        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[layer]
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return pooled.cpu().numpy()


def run_subword_baseline_abx(triplets: list[dict], model_name: str = "xlm-roberta-base", batch_size: int = 16):
    import numpy as np

    def cosine_distance(a, b):
        return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def evaluate_abx_by_langpair(triplets, embedder, layer=-1, batch_size=batch_size):
        scores_by_pair: dict = {}
        for start in range(0, len(triplets), batch_size):
            batch = triplets[start:start + batch_size]
            x = embedder.get_embeddings_batch([t["X"] for t in batch], layer)
            a = embedder.get_embeddings_batch([t["A"] for t in batch], layer)
            b = embedder.get_embeddings_batch([t["B"] for t in batch], layer)
            for i, t in enumerate(batch):
                pair = (t["X_lang"], t["A_lang"])
                correct = cosine_distance(x[i], a[i]) < cosine_distance(x[i], b[i])
                scores_by_pair.setdefault(pair, []).append(int(correct))
        return {p: float(np.mean(s)) for p, s in scores_by_pair.items()}

    embedder = SubwordEmbedder(model_name)
    by_pair = evaluate_abx_by_langpair(triplets, embedder)
    print(f"\n--- Subword ({model_name}) ABX baseline (X closer to true friend A than distractor B?) ---")
    for pair, score in sorted(by_pair.items()):
        print(f"  {pair[0]}-{pair[1]}: {score:.2%}")
    overall = sum(by_pair.values()) / len(by_pair)
    print(f"  overall: {overall:.2%}  (50% = chance)")
    return by_pair


def write_jsonl(triplets: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Wrote {len(triplets)} triplets to {path}")


def run_family(langs: dict[str, str], pairs: list[tuple[str, str]], to_latin, out_dir: str = "."):
    import os

    sentences = load_all_sentences(langs)

    print("\n=== Dataset 1: word-level true friends ===")
    word_pairs = build_word_level_pairs(sentences, langs, pairs, to_latin)
    word_triplets = make_word_triplets(word_pairs, sentences, to_latin)
    word_triplets = tokenizer_overlap_diagnostic(word_triplets, group_key="variation_type")
    run_subword_baseline_abx(word_triplets)
    write_jsonl(word_triplets, os.path.join(out_dir, "true_friends_words.jsonl"))

    print("\nBy variation type:", Counter(t["variation_type"] for t in word_triplets))
    print("By lang pair:", Counter((t["X_lang"], t["A_lang"]) for t in word_triplets))
    print("\nExamples:")
    for t in random.sample(word_triplets, min(10, len(word_triplets))):
        print(f"  [{t['variation_type']:12s}] {t['X_lang']}:{t['X']!r:20s} ~ {t['A_lang']}:{t['A']!r:20s} "
              f"(dist={t['norm_edit_distance']:.2f})  distractor B={t['B']!r}")

    print("\n=== Dataset 2: sentence-level true friends ===")
    sentence_triplets = make_sentence_triplets(sentences, langs, pairs, to_latin)
    sentence_triplets = tokenizer_overlap_diagnostic(sentence_triplets, group_key="X_lang")
    run_subword_baseline_abx(sentence_triplets)
    write_jsonl(sentence_triplets, os.path.join(out_dir, "true_friends_sentences.jsonl"))

    print("\nMean cognate density:",
          sum(t["cognate_density"] for t in sentence_triplets) / len(sentence_triplets))
    print("\nExamples:")
    for t in random.sample(sentence_triplets, min(5, len(sentence_triplets))):
        print(f"  [{t['X_lang']}-{t['A_lang']}, density={t['cognate_density']:.2f}]")
        print(f"    X: {t['X']}")
        print(f"    A: {t['A']}")
        print(f"    B: {t['B']}")

    return word_triplets, sentence_triplets
