"""Stream one FineWeb-2 language and write original/, romanized/ and mixed/ chunk shards.

Usage: python pretraining/prepare_corpus.py pol_Latn --out-root data/true_friends --budget-chunks 1220000
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translit import CYRILLIC_LANGS, transliterate  # noqa: E402

from mpixel.data.fineweb import create_measure_unit_patches_fn, split_text_by_patches  # noqa: E402

VARIANTS = ("original", "romanized", "mixed")


class ShardWriter:
    def __init__(self, directory: Path, prefix: str, chunks_per_file: int):
        self.directory, self.prefix, self.chunks_per_file = directory, prefix, chunks_per_file
        directory.mkdir(parents=True, exist_ok=True)
        self.index, self.in_file, self.f = 0, 0, None
        self.totals = {"chunks": 0, "patches": 0, "chars": 0, "words": 0}

    def _open(self):
        path = self.directory / f"{self.prefix}-train-{self.index:08d}.jsonl.gz"
        self.f = gzip.open(path, "wt", encoding="utf-8", compresslevel=6)

    def write(self, record: dict):
        if self.f is None:
            self._open()
        self.f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.in_file += 1
        self.totals["chunks"] += 1
        self.totals["patches"] += record["num_patches"]
        self.totals["chars"] += record["num_chars"]
        self.totals["words"] += record["num_words"]
        if self.in_file >= self.chunks_per_file:
            self.f.close()
            self.f, self.in_file = None, 0
            self.index += 1

    def close(self, metadata: dict):
        if self.f is not None:
            self.f.close()
        meta = dict(metadata, **self.totals, num_shards=self.index + (1 if self.in_file else 0))
        (self.directory / f"{self.prefix}-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def parallel_chunks(text: str, lang_code: str, measure, num_patches: int, piece_patches: int) -> list:
    """Chunks "<passage> <transliteration>", each <= num_patches."""
    out = []
    for piece in split_text_by_patches(text, measure, piece_patches):
        pair = piece["text"] + " " + transliterate(piece["text"], lang_code)
        cs = split_text_by_patches(pair, measure, num_patches)
        if len(cs) == 1:
            out.append(dict(cs[0], parallel=True))
        else:   # pair too long: cut the passage further
            for sub in split_text_by_patches(piece["text"], measure, piece_patches // 2):
                pair = sub["text"] + " " + transliterate(sub["text"], lang_code)
                out.extend(dict(c, parallel=True) for c in split_text_by_patches(pair, measure, num_patches))
    return out


def mixed_choice(doc_id: str, prob: float) -> bool:
    h = int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < prob


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("language", help="FineWeb-2 config, e.g. pol_Latn (eng_Latn -> FineWeb sample-100BT)")
    p.add_argument("--out-root", required=True)
    p.add_argument("--budget-chunks", type=int, required=True,
                   help="chunks (= training examples) of original/ text to write")
    p.add_argument("--num-patches", type=int, default=512, help="max patches per chunk (= PIXEL sequence length)")
    p.add_argument("--chunks-per-file", type=int, default=10_000)
    p.add_argument("--mix-prob", type=float, default=0.1,
                   help="share of Cyrillic documents written as parallel chunks in mixed/")
    p.add_argument("--parallel-patches", type=int, default=230,
                   help="max patches of the original passage in a parallel chunk")
    p.add_argument("--seed", type=int, default=4477)
    p.add_argument("--variants", default=",".join(VARIANTS))
    args = p.parse_args(argv)

    lang_code = args.language.split("_")[0]
    cyrillic = lang_code in CYRILLIC_LANGS
    variants = args.variants.split(",")
    if args.language == "eng_Latn":
        name, config = "HuggingFaceFW/fineweb", "sample-100BT"
    else:
        name, config = "HuggingFaceFW/fineweb-2", args.language
    stream = load_dataset(name, config, split="train", streaming=True).shuffle(seed=args.seed, buffer_size=10_000)

    measure = create_measure_unit_patches_fn(block_size=16, font_size=12, pad=1)
    prefix = f"fineweb2-{args.language}"
    for v in variants:   # also clears balance_corpus.py output
        d = Path(args.out_root) / v / args.language
        if d.exists():
            for f in list(d.glob(f"{prefix}-*")) + list(d.glob("surplus/*")):
                f.unlink()
    writers = {v: ShardWriter(Path(args.out_root) / v / args.language, prefix, args.chunks_per_file) for v in variants}
    n_docs = n_mixed = n_original_chunks = 0

    for doc in stream:
        text = doc.get("text")
        if not text:
            continue
        doc_id = str(doc.get("id", n_docs))
        parallel = cyrillic and mixed_choice(doc_id, args.mix_prob)
        n_mixed += parallel
        original_chunks = split_text_by_patches(text, measure, args.num_patches)   # drives the budget
        chunked, flags = {}, {}
        for v in variants:
            if v == "original" or (v == "mixed" and not parallel) or (v == "romanized" and not cyrillic):
                chunked[v], flags[v] = original_chunks, False
            elif v == "romanized":
                chunked[v], flags[v] = split_text_by_patches(transliterate(text, lang_code), measure, args.num_patches), True
            else:
                chunked[v], flags[v] = parallel_chunks(text, lang_code, measure, args.num_patches,
                                                       args.parallel_patches), True
        for v in variants:
            for i, c in enumerate(chunked[v]):
                writers[v].write({"language": args.language, "text": c["text"], "chunk-id": i,
                                  "num_patches": c["num_patches"], "num_words": c["num_words"],
                                  "num_chars": c["num_chars"], "id": doc_id,
                                  "transliterated": flags[v], "parallel": c.get("parallel", False)})
        n_original_chunks += len(original_chunks)
        n_docs += 1
        if n_docs % 2000 == 0:
            print(f"[{args.language}] docs={n_docs:,} chunks={n_original_chunks:,}/{args.budget_chunks:,} "
                  f"({n_original_chunks / args.budget_chunks:.1%})", file=sys.stderr, flush=True)
        if n_original_chunks >= args.budget_chunks:
            break

    meta = {"source_dataset": name, "source_config": config, "language": args.language,
            "max_seq_length": args.num_patches, "seed": args.seed, "num_documents": n_docs,
            "budget_chunks": args.budget_chunks, "mix_prob": args.mix_prob,
            "num_documents_parallel_in_mixed": n_mixed, "parallel_patches": args.parallel_patches,
            "original_chunks": n_original_chunks}
    for v, w in writers.items():
        w.close(dict(meta, variant=v))
    reached = n_original_chunks
    print(f"[{args.language}] done: {n_docs:,} docs, {reached:,} original chunks; written: "
          + ", ".join(f"{v} {w.totals['chunks']:,}" for v, w in writers.items())
          + ("" if reached >= args.budget_chunks else "  ** source exhausted before budget **"), file=sys.stderr)


if __name__ == "__main__":
    main()
    sys.stderr.flush()
    os._exit(0)   # HF streaming leaves non-daemon threads behind
