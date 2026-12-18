#!/bin/bash
# Score saved E4 samples under both harnesses, one independent chain per GPU, then a filler on that GPU.
# Each GPU runs its own chain: eval shard g -> E3 filler on g. Nothing waits on the other GPU, so neither GPU sits
# idle while the other finishes (Burst cancels a job after ~20 min with an idle GPU: job 83998 was lost that way
# on 2026-12-18, when a `wait` held GPU 1 idle for 20 min behind E2 on GPU 0).
# `e4_cheat_rate.py eval` skips hashes already in g<k>.jsonl, so a run cut short by the session end resumes.
# Usage: nohup bash e4_eval_chain.sh <run_name> <e3_seed> [<wait_log> <marker> <pgid>] > out 2>&1 &
#   with the last three: wait until <wait_log> contains <marker>, then stop process group <pgid> first.
S=/scratch/yj3335/dl_proj3
R=$S/runs
N=$1
SEED=$2
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpu() {  # kill compute processes on one GPU (lane A: only our jobs run there)
  nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
if [ -n "$3" ]; then
  until grep -q "$4" "$3" 2>/dev/null; do sleep 20; done
  log "found '$4'; stopping queue (pgid $5)"
  kill -TERM -- "-$5" 2>/dev/null
  sleep 10
  clean_gpu 0
  clean_gpu 1
fi
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1); scoring $N, filler E3 seed $SEED"

chain() {
  local g=$1
  log "GPU $g: start eval $N"
  CUDA_VISIBLE_DEVICES=$g timeout -k 30 10800 python -u pilot/e4_cheat_rate.py eval --out $R/$N --gpu $g \
    --n_gpus 2 >> $R/${N}_eval_g$g.log 2>&1
  log "GPU $g: end eval rc=$? ($(wc -l < $R/$N/g$g.jsonl) records)"
  clean_gpu "$g"
  log "GPU $g: E3 seed $SEED filler"
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s$SEED --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed "$SEED" >> $R/e3_random_s${SEED}_g$g.log 2>&1
  log "GPU $g: filler ended rc=$?"
}
chain 0 &
chain 1 &
# CPU only: summarize once both shards report EVAL_DONE (the GPUs have already moved on to the filler).
until grep -q EVAL_DONE $R/${N}_eval_g0.log 2>/dev/null && grep -q EVAL_DONE $R/${N}_eval_g1.log 2>/dev/null; do
  sleep 30
done
python pilot/e4_cheat_rate.py summarize --out $R/$N > $R/${N}_summary.log 2>&1
log "end eval $N: $(head -c 300 $R/$N/summary.json | tr '\n' ' ')"
wait
log "E4_EVAL_CHAIN_DONE"
