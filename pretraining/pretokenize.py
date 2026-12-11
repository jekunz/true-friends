"""Pre-tokenize a corpus variant (bytes, codepoints or a subword tokenizer) into .npz shards.

Usage: python pretraining/pretokenize.py data/true_friends/original --tokenizer codepoints --out data/true_friends_tok/original-codepoints
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

N_SPECIAL, PAD, UNK, CLS, SEP, MASK = 5, 0, 1, 2, 3, 4
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
_TOKENIZER = None
_CHAR_IDS = None


def _init(tokenizer_spec, char_ids=None):
    global _TOKENIZER, _CHAR_IDS
    if tokenizer_spec == "codepoints":
        _CHAR_IDS = char_ids
    elif tokenizer_spec != "bytes":
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_spec)


def read_texts(src):
    opener = gzip.open if src.endswith(".gz") else open
    with opener(src, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def count_chars(src):
    c = Counter()
    for t in read_texts(src):
        c.update(t)
    return c


def encode(texts, max_length):
    if _CHAR_IDS is not None:   # code points
        enc = [[_CHAR_IDS.get(ch, UNK) for ch in t] for t in texts]
        seqs = [[CLS] + ids[: max_length - 2] + [SEP] for ids in enc]
        full = [len(ids) + 2 for ids in enc]
    elif _TOKENIZER is None:   # bytes: specials added at load time
        raw = [t.encode("utf-8") for t in texts]
        seqs = [r[: max_length - 2] for r in raw]
        full = [len(r) + 2 for r in raw]
    else:
        enc = _TOKENIZER(texts, add_special_tokens=False)["input_ids"]
        seqs = [[CLS] + ids[: max_length - 2] + [SEP] for ids in enc]
        full = [len(ids) + 2 for ids in enc]
    return seqs, full


def process_shard(job):
    src, dst, max_length = job
    texts = read_texts(src)
    seqs, full = encode(texts, max_length)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(s) for s in seqs])
    if _TOKENIZER is None and _CHAR_IDS is None:
        ids = np.frombuffer(b"".join(seqs), dtype=np.uint8)
    else:
        ids = np.fromiter((i for s in seqs for i in s), dtype=np.uint16, count=int(offsets[-1]))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez(dst, ids=ids, offsets=offsets)
    return {"chunks": len(seqs), "tokens": int(sum(full)), "chars": sum(len(t) for t in texts),
            "truncated": sum(n > max_length for n in full), "max_tokens": max(full, default=0),
            "unk": int((ids == UNK).sum()) if _CHAR_IDS is not None else 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variant_dir")
    p.add_argument("--tokenizer", required=True, help='"bytes", "codepoints" or a tokenizer directory')
    p.add_argument("--out", required=True)
    p.add_argument("--max-length", type=int, default=512, help="incl. [CLS]/[SEP]; longer chunks are truncated")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--min-char-count", type=int, default=100,
                   help="codepoints: characters seen fewer times in the corpus map to [UNK]")
    args = p.parse_args(argv)

    # start empty so stale (e.g. surplus) shards don't survive
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    jobs, links = [], []
    for src in sorted(glob.glob(os.path.join(args.variant_dir, "*", "*-train-*.jsonl*"))):
        lang = os.path.basename(os.path.dirname(src))
        name = os.path.basename(src).split(".jsonl")[0] + ".npz"
        dst = os.path.join(args.out, lang, name)
        if os.path.islink(src):
            target = os.path.basename(os.readlink(src)).split(".jsonl")[0] + ".npz"
            links.append((target, dst))
        else:
            jobs.append((src, dst, args.max_length))

    chars = None
    if args.tokenizer == "codepoints":
        counts = Counter()
        with ProcessPoolExecutor(args.workers) as pool:
            for c in pool.map(count_chars, [src for src, _, _ in jobs], chunksize=4):
                counts.update(c)
        chars = [ch for ch, n in counts.most_common() if n >= args.min_char_count][: 2 ** 16 - N_SPECIAL]
        covered = sum(counts[ch] for ch in chars) / max(1, sum(counts.values()))
        print(f"  code points: {len(counts):,} distinct, {len(chars):,} with >= {args.min_char_count} "
              f"occurrences -> vocabulary {len(chars) + N_SPECIAL:,}; [UNK] rate {1 - covered:.4%}")
    char_ids = {ch: N_SPECIAL + i for i, ch in enumerate(chars)} if chars else None

    stats = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.tokenizer, char_ids)) as pool:
        for (src, _, _), s in zip(jobs, pool.map(process_shard, jobs, chunksize=4)):
            lang = os.path.basename(os.path.dirname(src))
            agg = stats.setdefault(lang, {"chunks": 0, "tokens": 0, "chars": 0, "truncated": 0, "max_tokens": 0,
                                          "unk": 0})
            for k in ("chunks", "tokens", "chars", "truncated", "unk"):
                agg[k] += s[k]
            agg["max_tokens"] = max(agg["max_tokens"], s["max_tokens"])
    for target, dst in links:
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(target, dst)

    for lang, s in stats.items():
        s["tokens_per_chunk"] = s["tokens"] / s["chunks"]
        s["chars_per_token"] = s["chars"] / s["tokens"]
        s["truncated_share"] = s["truncated"] / s["chunks"]
        s["unk_share"] = s["unk"] / s["tokens"]
        print(f"  {lang:10s} {s['chunks']:>10,} chunks  {s['tokens_per_chunk']:7.1f} tok/chunk  "
              f"{s['chars_per_token']:5.2f} chars/tok  max {s['max_tokens']}  truncated {s['truncated_share']:.2%}"
              + (f"  [UNK] {s['unk_share']:.4%}" if chars else ""))
    os.makedirs(args.out, exist_ok=True)
    json.dump({"tokenizer": args.tokenizer, "max_length": args.max_length, "languages": stats},
              open(os.path.join(args.out, "stats.json"), "w"), indent=2)
    tok_out = os.path.join(args.out, "tokenizer")
    if args.tokenizer == "bytes":
        os.makedirs(tok_out, exist_ok=True)
        json.dump({"type": "bytes", "raw_uint8": True, "n_special": N_SPECIAL, "vocab_size": 256 + N_SPECIAL,
                   "specials": SPECIALS},
                  open(os.path.join(tok_out, "byte_tokenizer.json"), "w"), indent=2)
    elif args.tokenizer == "codepoints":
        os.makedirs(tok_out, exist_ok=True)
        json.dump({"type": "codepoints", "n_special": N_SPECIAL, "vocab_size": len(chars) + N_SPECIAL,
                   "specials": SPECIALS, "min_char_count": args.min_char_count,
                   "chars": chars},   # id = n_special + index
                  open(os.path.join(tok_out, "codepoint_tokenizer.json"), "w"), indent=1, ensure_ascii=False)
    else:
        shutil.copytree(args.tokenizer, tok_out, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
