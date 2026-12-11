#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-corpus
#SBATCH --partition=berzelius-cpu
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -t 1-00:00:00

# Write the corpus variants for one language (one job per language).
#   sbatch pretraining/run_prepare_corpus.sh pol_Latn

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/envs/truefriends

export HF_HUB_CACHE=/proj/dl4nlp/users/x_jenku/cache/hub_cache
export HF_HOME=/proj/dl4nlp/users/x_jenku/cache/hf_home
export HF_ASSETS_CACHE=/proj/dl4nlp/users/x_jenku/cache/hf_assets
export XDG_CACHE_HOME=/proj/dl4nlp/users/x_jenku/cache/xdg

SCRIPT_DIR="/proj/dl4nlp/users/x_jenku/toktest/true_friends"
export MPIXEL="/proj/dl4nlp/users/x_jenku/mpixel"
if [ ! -d "$MPIXEL/mpixel" ]; then
    echo "ERROR: no mpixel checkout at MPIXEL=$MPIXEL"
    echo "  git clone https://github.com/ilkerkesen/mpixel.git $MPIXEL"
    echo "  (or set MPIXEL in this script to your existing checkout)"
    exit 1
fi
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/pretraining:$MPIXEL:${PYTHONPATH:-}"

LANGUAGE="${1:?usage: sbatch pretraining/run_prepare_corpus.sh <fineweb2 language, e.g. pol_Latn> [variants]}"
VARIANTS="${2:-original,romanized,mixed}"
DATA_ROOT="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/corpus"
CHUNKS_PER_LANGUAGE=1220000   # 100k steps x 256 chunks / 21 languages
MIX_PROB=0.1                  # share of parallel Cyrillic docs in mixed/

echo "======================================"
echo "True-friends corpus preparation"
echo "======================================"
echo "Language: $LANGUAGE"
echo "Variants: $VARIANTS"
echo "Output root: $DATA_ROOT"
echo "Chunks per language: $CHUNKS_PER_LANGUAGE"
echo "Mix probability: $MIX_PROB"
echo "======================================"

python pretraining/prepare_corpus.py "$LANGUAGE" \
    --out-root "$DATA_ROOT" \
    --budget-chunks $CHUNKS_PER_LANGUAGE \
    --mix-prob $MIX_PROB \
    --variants "$VARIANTS"

if [ $? -eq 0 ]; then
    echo "======================================"
    echo "Corpus preparation complete!"
    echo "Written to: $DATA_ROOT/{original,romanized,mixed}/$LANGUAGE"
    echo "======================================"
else
    echo "Corpus preparation failed!"
    exit 1
fi
