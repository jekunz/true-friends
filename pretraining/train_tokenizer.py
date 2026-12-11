"""Train a BPE tokenizer (specials at ids 0-4) on equal chunks per language of one corpus variant.

Usage: python pretraining/train_tokenizer.py data/true_friends/original --out tokenizers/original-bpe64k
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import re

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# drop URLs/base64-like runs from the sample so they take no vocab slots
LONG_RUN = re.compile(r"\S{101,}")


def sample_texts(variant_dir, per_lang, seed):
    rng = random.Random(seed)
    for lang in sorted(os.listdir(variant_dir)):
        shards = sorted(f for f in glob.glob(os.path.join(variant_dir, lang, "*-train-*.jsonl*")) if "-rep" not in f)
        rng.shuffle(shards)
        n = 0
        for shard in shards:
            with gzip.open(shard, "rt", encoding="utf-8") if shard.endswith(".gz") else open(shard, encoding="utf-8") as f:
                for line in f:
                    yield LONG_RUN.sub(" ", json.loads(line)["text"])
                    n += 1
                    if n >= per_lang:
                        break
            if n >= per_lang:
                break
        print(f"  {lang}: {n:,} chunks", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variant_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-size", type=int, default=64000)
    p.add_argument("--chunks-per-language", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    # BPE: the Unigram trainer fails here ("likelihood is NAN")
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=args.vocab_size, special_tokens=SPECIALS, min_frequency=2,
                                  limit_alphabet=1000, max_token_length=16, show_progress=False)
    tok.train_from_iterator(sample_texts(args.variant_dir, args.chunks_per_language, args.seed), trainer=trainer)
    assert [tok.token_to_id(t) for t in SPECIALS] == list(range(len(SPECIALS)))

    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    os.makedirs(args.out, exist_ok=True)
    fast.save_pretrained(args.out)
    print(f"saved {tok.get_vocab_size():,}-piece tokenizer to {args.out}")


if __name__ == "__main__":
    main()
