#!/bin/bash
#SBATCH --job-name=minirsi_laneb_s1
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# Lane B session 1 on Big Purple: checks, GPU smoke test, then laneb_session1.sh (~5 h; step limits add up to ~9 h).
# Stops within minutes if the node is unsuitable. Resubmit the same command to resume.
# Usage: sbatch scripts/hpc/bp_laneb_s1.sbatch 2e-5
LR=${1:?usage: sbatch scripts/hpc/bp_laneb_s1.sbatch <lr>}
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh

echo "== GPU smoke test"
CUDA_VISIBLE_DEVICES=0 timeout -k 30 900 python -u pilot/smoke_leaky_env.py --out "$DLP/runs/smoke_leaky_env_$SLURM_JOB_ID" \
  --data "$DLP/data/cifar10" --gpu 0 || stop "smoke test failed"

echo "== session 1 (lr $LR)"
bash scripts/hpc/laneb_session1.sh "$LR"

echo "== outputs"
rc=0
for f in e1_a100-80gb_devA/summary.json variant_refs_a100-80gb/refs.json "p1_80gb_pool_lr$LR/steps.jsonl"; do
  if [ -s "$DLP/runs/$f" ]; then echo "OK      runs/$f"; else echo "MISSING runs/$f"; rc=1; fi
done
grep -q P1_DONE "$DLP/runs/p1_80gb_pool_lr$LR.log" || { echo "INCOMPLETE: the 20-step check did not finish"; rc=1; }
exit $rc
