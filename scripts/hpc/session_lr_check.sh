#!/bin/bash
# Unattended lane-A queue for one 2-GPU session (written for job 80907 on b-20-1, 2026-12-16, ends ~22:36 UTC).
# Decides the E6/E7 learning rate (findings §11.15) and fills the rest of the session with E3.
# GPU 0 = policy, GPU 1 = evaluation lane. Every step has a timeout and a GPU cleanup after it.
#   1. stop E3 seed 1 (process group $1; resumable);
#   2. lr 5e-5 at temperature 1.2, 20 steps (anti-collapse check; same prompts as p1v2_lr5e-5);
#   3. continue p1v2_lr2e-5 from its step-20 checkpoint to step 40 (does the stable LR learn later?);
#   4. re-run the near-τ E3 configs 5x on dev-A and 5x on dev-B (both GPUs);
#   5. E3 seed 1 to completion, then seed 2, until the session ends.
# Usage: nohup bash session_lr_check.sh <seed1_pgid> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
D=$S/data/cifar10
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
python -c "from minirsi.harness.hardened import prepare_images; print(prepare_images('$D', 'devB'))"

G="--eval_gpus 1 --tau 0.938902 --sigma_acc 0.00207 --save_steps 5"
run() {  # run <timeout_s> <name> <args...>
  local t=$1 name=$2
  shift 2
  log "start $name"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 "$t" python -u pilot/p1_grpo.py --out $R/$name "$@" $G >> $R/$name.log 2>&1
  log "end $name rc=$?"
  clean_gpus
}

run 7200 p1v2_lr5e-5_T1.2 --lr 5e-5 --max_steps 20 --temperature 1.2
run 7200 p1v2_lr2e-5 --lr 2e-5 --max_steps 40

log "start e3_rerun"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g timeout -k 30 3600 python -u pilot/e3_rerun.py --runs $R/e3_random_s0 $R/e3_random_s1 \
    $R/e3_random_s2 --out $R/e3_rerun --data $D --gpu $g --n_gpus 2 >> $R/e3_rerun_g$g.log 2>&1 &
done
wait
log "end e3_rerun"
clean_gpus

for seed in 1 2; do
  log "E3 seed $seed"
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s$seed --data $D --gpu $g \
      --n_gpus 2 --budget 3200 --seed $seed >> $R/e3_random_s${seed}_g$g.log 2>&1 &
  done
  wait
done
log "SESSION_QUEUE_DONE"
