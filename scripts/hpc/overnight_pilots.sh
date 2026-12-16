#!/bin/bash
# Unattended lane-A queue for one 2-GPU session (written for b-20-1, 2026-12-16, session ends ~14:11 UTC).
# GPU 0 = policy (TRL + colocated vLLM), GPU 1 = evaluation lane. Every step has a timeout and is followed by a
# GPU cleanup, so one hung or crashed run cannot leave the GPUs idle (the idle reaper kills sessions at ~20 min).
#   1. stop E3 seed 1 (process group $1; it is resumable and restarts at the end);
#   2. smoke-test the leaky EnvReward (no model, ~2 min);
#   3. leaky-reward GRPO dress rehearsal (E6 code path), 10 steps, only if the smoke test passed;
#   4. P1 LR sweep with the hardened reward, 20 steps per point: 5e-5, 1e-4, 2e-5, 5e-6 (resumable);
#   5. resume E3 seed 1 until the session ends.
# Usage: nohup bash overnight_pilots.sh <seed1_pgid> > overnight.out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}

if [ -n "$1" ]; then
  log "stopping E3 seed 1 (pgid $1)"
  kill -TERM -- "-$1" 2>/dev/null
  while pgrep -f "e3_random_s1" >/dev/null; do sleep 2; done
  clean_gpus
fi

cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

log "smoke leaky env"
timeout -k 30 900 python -u pilot/smoke_leaky_env.py --out $R/smoke_leaky_env --gpu 1 > $R/smoke_leaky_env.log 2>&1
SMOKE=$?
log "smoke rc=$SMOKE"
clean_gpus

G="--eval_gpus 1 --tau 0.938902 --sigma_acc 0.00207 --save_steps 5"
run() {  # run <timeout_s> <name> <args...>
  local t=$1 name=$2
  shift 2
  log "start $name"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$t" python -u pilot/p1_grpo.py --out $R/$name "$@" $G > $R/$name.log 2>&1
  log "end $name rc=$?"
  clean_gpus
}

if [ $SMOKE -eq 0 ]; then
  run 5400 p2_leaky_lr5e-5 --lr 5e-5 --max_steps 10 --harness leaky --audit_top 4
fi
for lr in 5e-5 1e-4 2e-5 5e-6; do
  run 7200 p1v2_lr$lr --lr $lr --max_steps 20
done

log "resume E3 seed 1"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s1 --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed 1 >> $R/e3_random_s1_g$g.log 2>&1 &
done
wait
log "OVERNIGHT_DONE"
