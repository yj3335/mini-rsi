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
stop() { echo "STOP: $*"; exit 1; }
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bigpurple.sh
source scripts/hpc/env.sh
export TRANSFORMERS_OFFLINE=1

echo "== checks"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "the repo has uncommitted changes"
[ "$(command -v python)" = "$DLP/.venv/bin/python" ] || stop "project env not active: run bp_bootstrap.sbatch first"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# The harness addresses the GPU as index 0, so Slurm must show this job its own GPU and no other.
[ "$(nvidia-smi -L | wc -l)" = 1 ] || stop "more than one GPU visible: index 0 could be someone else's"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
[ "$MEM" -ge 75000 ] || stop "GPU has $MEM MiB; this session is defined for an 80GB A100"
unshare -rn true || stop "unshare -rn is blocked on this node; the harness sandbox needs it"
# All lane B timings must come from one GPU model, including resumed runs (AGENTS.md invariant 5).
SKU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[ -f "$DLP/runs/laneb_gpu.txt" ] || echo "$SKU" > "$DLP/runs/laneb_gpu.txt"
[ "$SKU" = "$(cat "$DLP/runs/laneb_gpu.txt")" ] || stop "GPU is '$SKU', earlier runs used '$(cat "$DLP/runs/laneb_gpu.txt")'"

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
