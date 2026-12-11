#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J tf-pixel
#SBATCH -C "thin"
#SBATCH -t 3-00:00:00
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8

# Pretrain PIXEL; args: variant, seed.
#   sbatch pretraining/run_pretrain_pixel.sh original 1

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/envs/truefriends

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"
export HF_DATASETS_CACHE="/proj/dl4nlp/users/x_jenku/.huggingface_cache/datasets"
export XDG_CACHE_HOME=/proj/dl4nlp/users/x_jenku/cache/xdg
# Triton builds a C helper: use system gcc, not a module wrapper
export CC=/usr/bin/gcc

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

VARIANT="${1:-original}"
SEED="${2:-1}"
DATA_DIR="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/corpus/$VARIANT"
OUTPUT_DIR="/proj/dl4nlp/users/x_jenku/true_friends_pretraining/runs/pixel-$VARIANT-s$SEED"
CONFIG="pretraining/configs/pixel.yaml"

# resume from last.ckpt if present
LAST_CKPT=$(ls -t "$OUTPUT_DIR"/lightning_logs/version_*/checkpoints/last.ckpt 2>/dev/null | head -1)
RESUME_FLAGS=""
[ -n "$LAST_CKPT" ] && RESUME_FLAGS="--ckpt_path $LAST_CKPT"

echo "========================================"
echo "True-friends pretraining: PIXEL"
echo "========================================"
echo "Variant: $VARIANT"
echo "Seed: $SEED"
echo "Data: $DATA_DIR"
echo "Config: $CONFIG"
echo "Output: $OUTPUT_DIR"
echo "GPUs: 8"
echo "Resume from: ${LAST_CKPT:-none}"
echo "========================================"

mkdir -p "$OUTPUT_DIR"

# srun, not torchrun: Lightning wants one SLURM task per GPU
srun python pretraining/pixel_launcher.py fit \
    --config "$CONFIG" \
    --model.config_path pretraining/configs/pixel-base-sdpa.json \
    --data.data_dir "$DATA_DIR" \
    --seed_everything "$SEED" \
    --trainer.num_nodes 1 \
    --trainer.devices 8 \
    --trainer.logger.init_args.save_dir "$OUTPUT_DIR" \
    $RESUME_FLAGS

if [ $? -eq 0 ]; then
    echo "Training completed successfully!"
    echo "Checkpoints and logs in: $OUTPUT_DIR"
else
    echo "Training failed!"
    exit 1
fi
