#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-charprobe
#SBATCH -C "thin"
#SBATCH -t 0-02:00:00
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1

# Cyrillic-Latin character probes (char_probes.py).
# Results: $CHAR_RESULTS/<run>[/step-XXXXXXX]/chars[_context].json
# Usage: sbatch pretraining/run_char_probe.sh [--steps all] [--context] [--overwrite] <run> [...]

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
CHAR_RESULTS="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/char_probes"
STEPS="final"
CONTEXT=""
OVERWRITE=""
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --steps) STEPS="$2"; shift 2 ;;
        --context) CONTEXT="--context"; shift ;;
        --overwrite) OVERWRITE="--overwrite"; shift ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
done
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && { echo "usage: sbatch pretraining/run_char_probe.sh [--steps all] [--context] <run name> [...]"; exit 1; }

echo "========================================"
echo "True-friends Cyrillic-Latin character probes"
echo "========================================"
echo "Runs: ${RUNS[*]}"
echo "Checkpoints: $STEPS"
echo "Results: $CHAR_RESULTS"
echo "========================================"

FAILED=""
for RUN in "${RUNS[@]}"; do
    python pretraining/char_probes.py --run-dir "$RUN_ROOT/$RUN" --out "$CHAR_RESULTS" --steps "$STEPS" $CONTEXT $OVERWRITE || FAILED="$FAILED $RUN"
done

if [ -z "$FAILED" ]; then
    echo "Character probes completed: ${RUNS[*]}"
    python pretraining/char_probes.py --summarize "$CHAR_RESULTS" --steps "$STEPS"
else
    echo "Character probes FAILED for:$FAILED"
    exit 1
fi
