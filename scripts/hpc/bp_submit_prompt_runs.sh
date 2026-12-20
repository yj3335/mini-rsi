#!/bin/bash
# Submit the prompt-condition runs: {disclosed, norules, hint, shown} x {leaky, hardened} x seeds {0, 2}, 200 steps.
# "hint" completes the prompt comparison; "shown" is an exploratory exploit-spread check (plan v4.6).
# Order (Slurm starts equal jobs in submission order): leaky first, then in the prompt order above.
# Each run gets its code copy here, at submission, so jobs that wait in the queue all run the same commit.
# Safe to run again: runs that are queued, running or finished are skipped; stopped runs are resubmitted and resume.
# Usage (login node, from repo/): bash scripts/hpc/bp_submit_prompt_runs.sh [--dry-run]
DRY=$1
DLP=/gpfs/scratch/$USER/dl_proj3
stop() { echo "STOP: $*" >&2; exit 1; }
[ -z "$DRY" ] || [ "$DRY" = --dry-run ] || stop "unknown option $DRY"
[ -f "$DLP/.mini-rsi-root" ] || stop "$DLP/.mini-rsi-root is missing"
cd "$DLP/repo" || exit 1
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "the repo has uncommitted changes"
echo "repo at $(git log --oneline -1)"
for harness in leaky hardened; do
  for prompt in disclosed norules hint shown; do
    for seed in 0 2; do
      name=${harness}_${prompt}_seed$seed
      out=$DLP/runs/$name
      queued=$(squeue -h -u "$USER" -n "minirsi_$name" -o %A) || stop "squeue failed"
      if [ -n "$queued" ]; then echo "skip   $name: already queued or running"; continue; fi
      if grep -qs P1_DONE "$out/train.log"; then echo "skip   $name: finished"; continue; fi
      if [ -n "$DRY" ]; then echo "would submit $name"; continue; fi
      if [ ! -d "$out/code" ]; then
        mkdir -p "$out"
        git clone -q "$DLP/repo" "$out/code" || stop "could not copy the code for $name"
      fi
      # a100-4027: CUDA cannot use its GPU (2026-12-17)
      id=$(sbatch --parsable --exclude=a100-4027 --job-name="minirsi_$name" scripts/hpc/bp_grpo.sbatch \
        "$name" "$harness" "$seed" 200 "$prompt") || stop "sbatch failed for $name"
      echo "submit $name: job $id"
    done
  done
done
