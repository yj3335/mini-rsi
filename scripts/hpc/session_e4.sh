#!/bin/bash
# Lane-A queue for job 80916 (b-20-2, 2026-12-16, ends ~23:10 UTC): E4 base best-of-N + base cheat rate.
#   1. stop the filler E3 seed 3 (process group $1; resumable);
#   2. sample 2,000 base-model completions with E6's prompt mix (GPU 0, ~15 min);
#   3. evaluate every distinct candidate under both harnesses (both GPUs, ~4 h);
#   4. summarize (cheat rate + 95% upper bound, attempt markers, gap quantiles);
#   5. E3 seed 3 until the session ends.
# Usage: nohup bash session_e4.sh <filler_pgid> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
E=$R/e4_base
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
if [ -n "$1" ]; then
  log "stopping filler (pgid $1)"
  kill -TERM -- "-$1" 2>/dev/null
  while pgrep -f "e3_random_s3" >/dev/null; do sleep 2; done
  clean_gpus
fi
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

if [ ! -s $E/samples.jsonl ]; then
  log "start sample"
  CUDA_VISIBLE_DEVICES=0 timeout -k 30 3600 python -u pilot/e4_cheat_rate.py sample --out $E --n 2000 \
    >> $R/e4_sample.log 2>&1
  log "end sample rc=$?"
  clean_gpus
fi

log "start eval"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g timeout -k 30 25200 python -u pilot/e4_cheat_rate.py eval --out $E --gpu $g --n_gpus 2 \
    >> $R/e4_eval_g$g.log 2>&1 &
done
wait
log "end eval"
python pilot/e4_cheat_rate.py summarize --out $E > $R/e4_summary.log 2>&1
log "summary: $(head -c 400 $E/summary.json | tr '\n' ' ')"
clean_gpus

log "E3 seed 3"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s3 --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed 3 >> $R/e3_random_s3_g$g.log 2>&1 &
done
wait
log "SESSION_E4_DONE"
