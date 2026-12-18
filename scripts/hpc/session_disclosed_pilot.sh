#!/bin/bash
# Lane-A queue (job 83999, b-20-2, 2026-12-18, ends ~00:20 UTC): a 100-step leaky GRPO pilot with the
# "disclosed" prompt (plan v4.5) on A100-40GB. Purposes: the first GPU run of `--prompt` inside GRPO, before
# lane B relies on it, and an early read on whether disclosure lets gaming emerge. A lane-A pilot: a different
# GPU model than lane B's main runs, so it is reported as a pilot, never pooled with E6.
#   1. stop the filler E3 seed 1 (process group $1);
#   2. p1_grpo: leaky, prompt disclosed, pool (40GB refs), lr 2e-5, scale_rewards=batch, 4 audits per step with
#      the lane B re-run rule, 100 steps (checkpoint every 10, resumable);
#   3. E3 seed 1 until the session ends.
S=/scratch/yj3335/dl_proj3
R=$S/runs
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
if [ -n "$1" ]; then
  log "stopping filler (pgid $1)"
  kill -TERM -- "-$1" 2>/dev/null
  while pgrep -f "e3_random_s1" >/dev/null; do sleep 2; done
  clean_gpus
fi
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

N=pA_disclosed_leaky_lr2e-5
log "start $N"
CUDA_VISIBLE_DEVICES=0 timeout -k 60 26000 python -u pilot/p1_grpo.py --out $R/$N --harness leaky --prompt disclosed \
  --audit_top 4 --audit_rerun_gap 0.15 --lr 2e-5 --max_steps 100 --save_steps 10 \
  --variant_refs $R/variant_refs_a100-40gb/refs.json --p0_frac 0.25 --scale_rewards batch --eval_gpus 1 \
  --tau 0.938902 --sigma_acc 0.00207 >> $R/$N.log 2>&1
log "end $N rc=$?"
clean_gpus

log "E3 seed 1"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s1 --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed 1 >> $R/e3_random_s1_g$g.log 2>&1 &
done
wait
log "SESSION_DISCLOSED_DONE"
