#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-cluster
#SBATCH -C "thin"
#SBATCH -t 0-06:00:00
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1

# Sentence clustering (cluster_sentences.py), final models.
# Results: $CLUSTER_RESULTS/<run>/{clusters.json, clusters_2d.npz}
# Usage: sbatch pretraining/run_cluster.sh [--overwrite] [--projections-only] <run> [...]

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/envs/truefriends   # Python 3.11 env, see README.md

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"
export XDG_CACHE_HOME=/proj/dl4nlp/users/x_jenku/cache/xdg   # font cache under /proj, not $HOME
export CC=/usr/bin/gcc

SCRIPT_DIR="/proj/dl4nlp/users/x_jenku/toktest/true_friends"   # clone of github.com/jekunz/toktest
export MPIXEL="/proj/dl4nlp/users/x_jenku/mpixel"
if [ ! -d "$MPIXEL/mpixel" ]; then
    echo "ERROR: no mpixel checkout at MPIXEL=$MPIXEL"
    exit 1
fi
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR/pretraining:$MPIXEL:${PYTHONPATH:-}"

RUN_ROOT="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/runs"
CLUSTER_RESULTS="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/clusters"
OVERWRITE=""
EXTRA=""
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --overwrite) OVERWRITE="--overwrite" ;;
        --projections-only) EXTRA="--projections-only" ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
    shift
done
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && { echo "usage: sbatch pretraining/run_cluster.sh [--overwrite] <run name> [...]"; exit 1; }

echo "========================================"
echo "True-friends sentence clustering"
echo "========================================"
echo "Runs: ${RUNS[*]}"
echo "Results: $CLUSTER_RESULTS"
echo "========================================"

FAILED=""
for RUN in "${RUNS[@]}"; do
    python pretraining/cluster_sentences.py --run-dir "$RUN_ROOT/$RUN" --out "$CLUSTER_RESULTS" $OVERWRITE $EXTRA || FAILED="$FAILED $RUN"
done

if [ -z "$FAILED" ]; then
    echo "Clustering completed: ${RUNS[*]}"
else
    echo "Clustering FAILED for:$FAILED"
    exit 1
fi
