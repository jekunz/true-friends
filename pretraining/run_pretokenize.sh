#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-pretok
#SBATCH --partition=berzelius-cpu
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -t 1-00:00:00

# Balance, train BPE and pre-tokenize one variant ("codepoints" as 2nd arg: code points only).
#   sbatch pretraining/run_pretokenize.sh original

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/envs/truefriends

export HF_HUB_CACHE=/proj/dl4nlp/users/x_jenku/cache/hub_cache
export HF_HOME=/proj/dl4nlp/users/x_jenku/cache/hf_home
export HF_ASSETS_CACHE=/proj/dl4nlp/users/x_jenku/cache/hf_assets
export XDG_CACHE_HOME=/proj/dl4nlp/users/x_jenku/cache/xdg

SCRIPT_DIR="/proj/dl4nlp/users/x_jenku/toktest/true_friends"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/pretraining:${PYTHONPATH:-}"

VARIANT="${1:?usage: sbatch pretraining/run_pretokenize.sh <original|romanized|mixed> [codepoints]}"
ONLY="${2:-}"
DATA_ROOT="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/corpus"
TOK_ROOT="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/tokenized"
CHUNKS_PER_LANGUAGE=1220000
VOCAB_SIZE=64000
NUM_PROC=12

echo "======================================"
echo "True-friends tokenizer + pre-tokenization"
echo "======================================"
echo "Variant: $VARIANT"
echo "Corpus: $DATA_ROOT/$VARIANT"
echo "Output: $TOK_ROOT"
echo "Vocabulary size: $VOCAB_SIZE"
echo "======================================"

set -e
if [ "$ONLY" != "codepoints" ]; then
python pretraining/balance_corpus.py "$DATA_ROOT/$VARIANT" --target-chunks $CHUNKS_PER_LANGUAGE

python pretraining/train_tokenizer.py "$DATA_ROOT/$VARIANT" \
    --out "$TOK_ROOT/tokenizers/$VARIANT-bpe64k" \
    --vocab-size $VOCAB_SIZE \
    --chunks-per-language 100000

python pretraining/pretokenize.py "$DATA_ROOT/$VARIANT" \
    --tokenizer "$TOK_ROOT/tokenizers/$VARIANT-bpe64k" \
    --out "$TOK_ROOT/$VARIANT-bpe64k" \
    --max-length 512 \
    --workers $NUM_PROC

python pretraining/pretokenize.py "$DATA_ROOT/$VARIANT" \
    --tokenizer bytes \
    --out "$TOK_ROOT/$VARIANT-bytes" \
    --max-length 2560 \
    --workers $NUM_PROC
fi

python pretraining/pretokenize.py "$DATA_ROOT/$VARIANT" \
    --tokenizer codepoints \
    --out "$TOK_ROOT/$VARIANT-codepoints" \
    --max-length 1536 \
    --min-char-count 100 \
    --workers $NUM_PROC
set +e

echo "======================================"
echo "Pre-tokenization complete!"
echo "Subword data: $TOK_ROOT/$VARIANT-bpe64k"
echo "Byte data:    $TOK_ROOT/$VARIANT-bytes"
echo "Code points:  $TOK_ROOT/$VARIANT-codepoints"
echo "======================================"
