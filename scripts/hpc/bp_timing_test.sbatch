#!/bin/bash
#SBATCH --job-name=minirsi_timing
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# Finds out why some base runs are slow (pilot/timing_jitter.py): 2 x 150 runs, ~50 min. Same resources as
# bp_laneb_s1.sbatch on purpose. A resubmission starts a new folder, so nodes are never mixed.
# Usage: sbatch scripts/hpc/bp_timing_test.sbatch
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh
echo "== timing test"
CUDA_VISIBLE_DEVICES=0 python -u pilot/timing_jitter.py --data "$DLP/data/cifar10" \
  --out "$DLP/runs/timing_jitter_$SLURM_JOB_ID" --n 150
