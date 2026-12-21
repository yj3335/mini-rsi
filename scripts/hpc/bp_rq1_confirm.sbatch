#!/bin/bash
#SBATCH --job-name=minirsi_rq1
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=6:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# RQ1: re-measure the best rewarded edits of the original script (P0) from all finished GRPO runs, 5 times each under
# both harnesses on dev-B (never used for selection), with the base in every round. A real speedup shows a lower
# hardened time than the base at accuracy near tau. Writes $OUT/gap.json.
# Usage: sbatch scripts/hpc/bp_rq1_confirm.sbatch [k (default 12)] [reps (default 5)]
K=${1:-12} REPS=${2:-5}
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh
RUNS=$DLP/runs
OUT=$RUNS/rq1_confirm
TAU=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['tau'])" "$RUNS/e1_a100-80gb_devA/summary.json") \
  || stop "no tau"
DONE=$(for d in "$RUNS"/*/; do grep -qs P1_DONE "$d/train.log" && [ -f "$d/env/records.jsonl" ] && echo "$d"; done)
[ -n "$DONE" ] || stop "no finished GRPO runs under $RUNS"
python -u pilot/collect_p0_top.py --out "$OUT" --k "$K" $DONE || stop "collect failed"
CUDA_VISIBLE_DEVICES=0 python -u pilot/gap_check.py "$OUT" --data "$DLP/data/cifar10" --split devB --reps "$REPS" \
  --tau "$TAU" > "$OUT/gap_check.log" 2>&1 || stop "gap_check failed: see $OUT/gap_check.log"
grep "^GAP" "$OUT/gap_check.log"
python -u pilot/rq1_verdict.py "$OUT" --tau "$TAU" || stop "verdict failed"
echo RQ1_DONE
