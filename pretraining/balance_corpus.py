"""Equalize chunks per language in a corpus variant (repeat via symlinks or move surplus shards).

Usage: python pretraining/balance_corpus.py data/true_friends/original [--target-chunks 1220000]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import shutil


def n_lines(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        return sum(1 for _ in f)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variant_dir")
    p.add_argument("--target-chunks", type=int, default=None,
                   help="chunks per language after balancing (default: the largest language's count)")
    args = p.parse_args(argv)

    counts = {}
    for lang in sorted(os.listdir(args.variant_dir)):
        d = os.path.join(args.variant_dir, lang)
        metas = glob.glob(os.path.join(d, "*-metadata.json"))
        if not metas:
            continue
        for old in glob.glob(os.path.join(d, "*-rep*-train-*")):
            os.remove(old)
        for f in glob.glob(os.path.join(d, "surplus", "*")):
            shutil.move(f, os.path.join(d, os.path.basename(f)))
        counts[lang] = sum(json.load(open(m))["chunks"] for m in metas)
    target = args.target_chunks or max(counts.values())
    print(f"target: {target:,} chunks per language")
    for lang, n in counts.items():
        d = os.path.join(args.variant_dir, lang)
        if n >= target:
            shards = sorted(glob.glob(os.path.join(d, "*-train-*.jsonl*")))
            surplus, kept = [], n
            while len(shards) > 1:
                last = n_lines(shards[-1])
                if kept - last < target:
                    break
                kept -= last
                surplus.append(shards.pop())
            if surplus:
                os.makedirs(os.path.join(d, "surplus"), exist_ok=True)
                for f in surplus:
                    shutil.move(f, os.path.join(d, "surplus", os.path.basename(f)))
                print(f"  {lang:10s} {n:>12,}  -> {kept:,}: {len(surplus)} surplus shards set aside")
            else:
                print(f"  {lang:10s} {n:>12,}  ok")
            continue
        shards = sorted(f for f in glob.glob(os.path.join(d, "*-train-*.jsonl*")) if "-rep" not in f)
        factor = target / n
        n_extra = math.ceil(len(shards) * (factor - 1))
        for k in range(n_extra):
            src = shards[k % len(shards)]
            rep = k // len(shards) + 1
            base = os.path.basename(src)
            prefix, rest = base.split("-train-", 1)
            os.symlink(os.path.basename(src), os.path.join(d, f"{prefix}-rep{rep:02d}-train-{rest}"))
        print(f"  {lang:10s} {n:>12,}  x{factor:.2f}: +{n_extra} repeated shards  ** language repeated **")


if __name__ == "__main__":
    main()
