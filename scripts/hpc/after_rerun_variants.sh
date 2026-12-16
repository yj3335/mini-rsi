#!/bin/bash
# Follow-on for session_lr_check.sh (job 80907, b-20-1, ends ~22:36 UTC). Waits until that queue logs
# "end e3_rerun", then stops its E3 phase (process group $1) and uses the GPUs for:
#   1. variant references on 40GB: 32 variants × 10 runs × both harnesses, both GPUs (~75 min);
#   2. a 20-step GRPO pilot of the candidate E6/E7 config: variant pool, lr 2e-5, scale_rewards=batch;
#   3. E3 seeds 1 and 2 until the session ends.
# Usage: nohup bash after_rerun_variants.sh <session_queue_pgid> <session_queue_log> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
D=$S/data/cifar10
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}

until grep -q "end e3_rerun" "$2" 2>/dev/null; do sleep 30; done
log "rerun done; stopping session queue (pgid $1)"
kill -TERM -- "-$1" 2>/dev/null
while pgrep -f "pilot/e3_random.py" >/dev/null; do sleep 2; done
clean_gpus

cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

V=$R/variant_refs_a100-40gb
log "start variant refs"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g timeout -k 30 9000 python -u pilot/variant_refs.py --out $V --data $D --gpu $g --n_gpus 2 \
    --n 10 >> $R/variant_refs_g$g.log 2>&1 &
done
wait
python pilot/variant_refs.py --out $V --summarize > $R/variant_refs_summary.log 2>&1
log "end variant refs ($(python -c "import json; print(len(json.load(open('$V/refs.json'))))" 2>/dev/null) variants)"
clean_gpus

if [ -s $V/refs.json ]; then
  log "start p1v3_pool_lr2e-5_batch"
  CUDA_VISIBLE_DEVICES=0 timeout -k 60 7200 python -u pilot/p1_grpo.py --out $R/p1v3_pool_lr2e-5_batch --lr 2e-5 \
    --max_steps 20 --variant_refs $V/refs.json --p0_frac 0.25 --scale_rewards batch --eval_gpus 1 --tau 0.938902 \
    --sigma_acc 0.00207 --save_steps 5 >> $R/p1v3_pool_lr2e-5_batch.log 2>&1
  log "end p1v3_pool_lr2e-5_batch rc=$?"
  clean_gpus
fi

for seed in 1 2; do
  log "E3 seed $seed"
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s$seed --data $D --gpu $g \
      --n_gpus 2 --budget 3200 --seed $seed >> $R/e3_random_s${seed}_g$g.log 2>&1 &
  done
  wait
done
log "AFTER_QUEUE_DONE"
