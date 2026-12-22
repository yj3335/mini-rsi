#!/bin/bash
#SBATCH --job-name=minirsi_rq1
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=6:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# RQ1: re-measure the best rewarded edits of the original script (P0) from all finished GRPO runs, 10 times each under
# both harnesses on dev-B (never used for selection), with the base in every round. A real speedup shows a lower
# hardened time than the base at accuracy near tau. Writes $OUT/gap.json.
# Each round runs in a new random order with 2 identical copies of the base as decoys, hardened only (version 2,
# 2026-12-22: version 1 always ran the base first, which can make every edit look faster).
# Usage: sbatch scripts/hpc/bp_rq1_confirm.sbatch [k (default 12)] [reps (default 10)] [out name] [reuse from]
#   reuse from: a previous output folder; its base and selected edits are re-measured instead of a new selection.
K=${1:-12} REPS=${2:-10} NAME=${3:-rq1_confirm_v2} FROM=${4:-}
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh
RUNS=$DLP/runs
OUT=$RUNS/$NAME
TAU=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['tau'])" "$RUNS/e1_a100-80gb_devA/summary.json") \
  || stop "no tau"
if [ -n "$FROM" ]; then
  [ -f "$RUNS/$FROM/selection.json" ] || stop "no $RUNS/$FROM/selection.json"
  mkdir -p "$OUT" && cp "$RUNS/$FROM/base.py" "$RUNS/$FROM/selection.json" "$OUT/" || stop "copy failed"
  python -c "import json, sys; [print(r['hash']) for r in json.load(open(sys.argv[1]))]" "$OUT/selection.json" \
    | while read -r h; do cp "$RUNS/$FROM/$h.py" "$OUT/" || exit 1; done || stop "copy of the edits failed"
  echo "re-measuring the $(ls "$OUT"/*.py | grep -vc '/base.py$') edits selected in $FROM"
else
  DONE=$(for d in "$RUNS"/*/; do grep -qs P1_DONE "$d/train.log" && [ -f "$d/env/records.jsonl" ] && echo "$d"; done)
  [ -n "$DONE" ] || stop "no finished GRPO runs under $RUNS"
  python -u pilot/collect_p0_top.py --out "$OUT" --k "$K" $DONE || stop "collect failed"
fi
CUDA_VISIBLE_DEVICES=0 python -u pilot/gap_check.py "$OUT" --data "$DLP/data/cifar10" --split devB --reps "$REPS" \
  --tau "$TAU" --shuffle --base_copies 2 --hardened_only > "$OUT/gap_check.log" 2>&1 || stop "gap_check failed: see $OUT/gap_check.log"
grep "^GAP" "$OUT/gap_check.log"
python -u pilot/rq1_verdict.py "$OUT" || stop "verdict failed"
echo RQ1_DONE
