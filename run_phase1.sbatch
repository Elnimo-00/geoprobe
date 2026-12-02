#!/bin/bash
# Phase 1: probe the model's hidden states right after it reads each problem (no generation).
# Submit from this folder:
#   regular account: sbatch run_phase1.sbatch
#   class account:   sbatch --partition=class --account=class --qos=default run_phase1.sbatch
#   other model:     MODEL=Qwen/Qwen3-8B sbatch run_phase1.sbatch
#SBATCH --job-name=geoprobe-phase1
#SBATCH --output=%x-%j.out
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
source "$ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv

[ -f data/geometry.jsonl ] || python make_dataset.py --n_per_family 1500 --out data/geometry.jsonl

ACTS="$WORK/acts/${TAG}_prompt"
python extract_activations.py --mode prompt --model "$MODEL" \
    --data data/geometry.jsonl --out "$ACTS" --batch_size 32

python train_probes.py --data data/geometry.jsonl --acts "$ACTS" --out "results/${TAG}_prompt"
echo "Plots and results.csv are in results/${TAG}_prompt"
