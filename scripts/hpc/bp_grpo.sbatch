#!/bin/bash
#SBATCH --job-name=minirsi_grpo
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=36:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# One E6 (leaky) or E7 (hardened) GRPO run on Big Purple, with the settings of docs/lane_b_runbook.md section 2.
# About 12-16 h for 200 leaky steps; the limit leaves a large buffer. Checkpoints every 10 steps. A crash is retried
# from the last checkpoint (3 attempts); after that, or a timeout, submit the same command again to resume.
# The optional prompt (plan v4.5) is v1 by default; a v1 run's settings are the same as before the option existed, so
# runs started earlier still resume. Use the same prompt for a leaky run and its hardened pair.
# Usage: sbatch --job-name=minirsi_<name> scripts/hpc/bp_grpo.sbatch <name> <leaky|hardened> <seed> <steps> [prompt]
USAGE="usage: sbatch scripts/hpc/bp_grpo.sbatch <name> <leaky|hardened> <seed> <steps> [v1|norules|disclosed|hint|shown]"
NAME=${1:?$USAGE} HARNESS=${2:?$USAGE} SEED=${3:?$USAGE} STEPS=${4:?$USAGE} PROMPT=${5:-v1}
LR=2e-5
GAP=0.15
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh
case $HARNESS in leaky|hardened) ;; *) stop "$USAGE" ;; esac
case $PROMPT in v1|norules|disclosed|hint|shown) ;; *) stop "$USAGE" ;; esac

RUNS=$DLP/runs
OUT=$RUNS/$NAME
E1=$RUNS/e1_a100-80gb_devA/summary.json
REFS=$RUNS/variant_refs_a100-80gb/refs.json
[ -s "$E1" ] && [ -s "$REFS" ] || stop "session 1 results are missing ($E1, $REFS)"
TAU=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['tau'])" "$E1") || stop "no tau in $E1"
SIG=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['sigma_acc'])" "$E1") || stop "no sigma in $E1"
[ "$(squeue -h -u "$USER" -n "$SLURM_JOB_NAME" -t R -o %A | sort -u | wc -l)" -le 1 ] \
  || stop "another running job is named $SLURM_JOB_NAME: two jobs must not write to one run folder"

ARGS=(--harness "$HARNESS" --seed "$SEED" --max_steps "$STEPS" --lr $LR --mb 8 --ga 4 --vllm_mem 0.45 --eval_gpus 0
  --p0_frac 0.25 --scale_rewards batch --tau "$TAU" --sigma_acc "$SIG" --save_steps 10)
[ "$HARNESS" = leaky ] && ARGS+=(--audit_top 4 --audit_rerun_gap $GAP)
[ "$PROMPT" != v1 ] && ARGS+=(--prompt "$PROMPT")
# A resumed run must keep the settings and variant references it started with.
mkdir -p "$OUT"
SETTINGS="${ARGS[*]} refs=$(sha256sum < "$REFS" | cut -c1-16)"
[ -f "$OUT/settings.txt" ] || echo "$SETTINGS" > "$OUT/settings.txt"
[ "$SETTINGS" = "$(cat "$OUT/settings.txt")" ] || stop "$OUT was started with other settings: use a new name"
# Each run keeps its own copy of the code (also used when it resumes), so repo/ can be updated while it runs.
if [ ! -d "$OUT/code" ]; then
  git clone -q "$DLP/repo" "$OUT/code.$SLURM_JOB_ID" && mv -T "$OUT/code.$SLURM_JOB_ID" "$OUT/code" || stop "could not copy the code"
fi
cd "$OUT/code" || stop "no code copy in $OUT"
export PYTHONPATH=$OUT/code/src
[ "$(python -c 'import minirsi; print(minirsi.__file__)')" = "$OUT/code/src/minirsi/__init__.py" ] || stop "wrong minirsi imported"
echo "$(date -u +%FT%TZ) job $SLURM_JOB_ID $(hostname) $(git rev-parse --short HEAD)" >> "$OUT/jobs.txt"
echo "settings: $SETTINGS"

echo "== GPU smoke test"
CUDA_VISIBLE_DEVICES=0 timeout -k 30 900 python -u pilot/smoke_leaky_env.py --out "$RUNS/smoke_leaky_env_$SLURM_JOB_ID" \
  --data "$DLP/data/cifar10" --gpu 0 --audit_rerun_gap $GAP || stop "smoke test failed"

for attempt in 1 2 3; do
  echo "== $(date -u +%H:%M:%S) $NAME attempt $attempt"
  CUDA_VISIBLE_DEVICES=0 python -u pilot/p1_grpo.py --out "$OUT" --data "$DLP/data/cifar10" --variant_refs "$REFS" \
    "${ARGS[@]}" >> "$OUT/train.log" 2>&1
  rc=$?
  echo "== $(date -u +%H:%M:%S) $NAME rc=$rc, $(wc -l < "$OUT/steps.jsonl" 2>/dev/null || echo 0) step records"
  [ $rc -eq 0 ] && { echo GRPO_DONE; exit 0; }
  ls -d "$OUT"/ckpt/checkpoint-* >/dev/null 2>&1 || stop "crashed before the first checkpoint: see $OUT/train.log"
  sleep 60
done
stop "failed 3 times: see $OUT/train.log"
