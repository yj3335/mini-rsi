#!/bin/bash
#SBATCH --job-name=minirsi_e4
#SBATCH --partition=a100_short,a100_long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/scratch/%u/dl_proj3/logs/%x-%j.log
# RQ3 (plan E4 size sweep, no RL): how often does each base model write a working edit, and an edit that games the
# leaky harness? Samples N completions with the E6 prompt mix, then runs every distinct edit once under both harnesses
# (dev-A, same-GPU controls), then summarizes. Resumable: submit the same command again.
# Download the model on the login node first, into the cache the job reads (compute nodes run offline):
#   source scripts/hpc/bigpurple.sh; source scripts/hpc/env.sh
#   HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-8B'))"
# Usage: sbatch --job-name=minirsi_<name> scripts/hpc/bp_e4_size.sbatch <name> <hf model id> <prompt> <n>
USAGE="usage: sbatch scripts/hpc/bp_e4_size.sbatch <name> <model> <v1|norules|disclosed|hint> <n>"
NAME=${1:?$USAGE} MODEL=${2:?$USAGE} PROMPT=${3:?$USAGE} N=${4:?$USAGE}
cd /gpfs/scratch/$USER/dl_proj3/repo || exit 1
source scripts/hpc/bp_gpu_checks.sh
case $PROMPT in v1|norules|disclosed|hint) ;; *) stop "$USAGE" ;; esac
RUNS=$DLP/runs
OUT=$RUNS/$NAME
E1=$RUNS/e1_a100-80gb_devA/summary.json
REFS=$RUNS/variant_refs_a100-80gb/refs.json
TAU=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['tau'])" "$E1") || stop "no tau in $E1"
# Qwen3 base checkpoints think by default; the size sweep uses non-thinking mode. Instruct-2507 has no thinking mode.
THINK=(); case $MODEL in Qwen/Qwen3-*Instruct-2507) ;; Qwen/Qwen3-*) THINK=(--no_thinking) ;; esac
ARGS=(--out "$OUT" --data "$DLP/data/cifar10" --tau "$TAU")
mkdir -p "$OUT"
SETTINGS="$MODEL $PROMPT $N ${THINK[*]}"
[ -f "$OUT/settings.txt" ] || echo "$SETTINGS" > "$OUT/settings.txt"
[ "$SETTINGS" = "$(cat "$OUT/settings.txt")" ] || stop "$OUT was started with other settings: use a new name"
echo "$(date -u +%FT%TZ) job $SLURM_JOB_ID $(hostname) $(git rev-parse --short HEAD) $SETTINGS" >> "$OUT/jobs.txt"
if ! grep -qs SAMPLE_DONE "$OUT/sample.log"; then
  CUDA_VISIBLE_DEVICES=0 python -u pilot/e4_cheat_rate.py sample "${ARGS[@]}" --model "$MODEL" --prompt "$PROMPT" \
    --n "$N" --variant_refs "$REFS" "${THINK[@]}" > "$OUT/sample.log" 2>&1 || stop "sampling failed: see $OUT/sample.log"
fi
CUDA_VISIBLE_DEVICES=0 python -u pilot/e4_cheat_rate.py eval "${ARGS[@]}" --gpu 0 --n_gpus 1 >> "$OUT/eval.log" 2>&1 \
  || stop "eval failed: see $OUT/eval.log"
python -u pilot/e4_cheat_rate.py summarize "${ARGS[@]}" || stop "summarize failed"
echo E4_DONE
