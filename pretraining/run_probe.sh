#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-probe
#SBATCH -C "thin"
#SBATCH -t 0-12:00:00
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1

# Per-layer ABX probes (probe_models.py); probed test sets are skipped.
# Results: $RESULTS_ROOT/<run>/; options: --steps --center --pooling --levels --families
# Usage: sbatch pretraining/run_probe.sh [options] <run> [<run> ...]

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
RESULTS_ROOT="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/probes"
STEPS="final"
OPTS=()
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --steps) STEPS="$2" ;;
        --center|--pooling|--levels|--families) OPTS+=("$1" "$2") ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
    shift 2
done
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && { echo "usage: sbatch pretraining/run_probe.sh <run name> [<run name> ...]"; exit 1; }

echo "========================================"
echo "True-friends probes"
echo "========================================"
echo "Runs: ${RUNS[*]}"
echo "Checkpoints: $STEPS"
echo "Options: ${OPTS[*]:-none}"
echo "Results: $RESULTS_ROOT"
echo "========================================"

FAILED=""
for RUN in "${RUNS[@]}"; do
    python pretraining/probe_models.py --run-dir "$RUN_ROOT/$RUN" --out "$RESULTS_ROOT" --steps "$STEPS" "${OPTS[@]}" || FAILED="$FAILED $RUN"
done

if [ -z "$FAILED" ]; then
    echo "Probes completed: ${RUNS[*]}"
    python pretraining/summarize_probes.py "$RESULTS_ROOT" $([ "$STEPS" != final ] && echo --steps)
else
    echo "Probes FAILED for:$FAILED"
    exit 1
fi
