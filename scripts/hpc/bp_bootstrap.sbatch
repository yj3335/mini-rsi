#!/bin/bash
#SBATCH --job-name=minirsi_bootstrap
#SBATCH --partition=data_mover
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# Env, model, data and split-hash check on Big Purple (data_mover: internet, no GPU). Safe to resubmit.
# The GPU smoke test that bootstrap_node.sh skips here runs at the start of bp_laneb_s1.sbatch.
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bigpurple.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
bash scripts/hpc/bootstrap_node.sh
