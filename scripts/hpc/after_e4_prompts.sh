#!/bin/bash
# Follow-on for session_e4_prompts.sh (job 83998, b-20-9, ends ~00:12 UTC). When that queue logs
# "end eval disclosed", it stops the queue's E3 filler (process group $1) and uses both GPUs for:
#   1. E2 harness validity (GPU 0): 5 honest edits + 7 exploits (3 of them inside the plausibility gate) through
#      both harnesses, 5 rounds (`make_e2_corpus.py` + `gap_check.py`, ~25 min);
#   2. at the same time (GPU 1): 1,000 base-model samples with the "hint" prompt;
#   3. the hint samples under both harnesses (both GPUs, ~1.6 h) + summary;
#   4. E3 seed 2 until the session ends.
# DO NOT REUSE: step 1-2's `wait` held GPU 1 idle for 20 min behind E2 on GPU 0, and Burst's idle-GPU kill
# cancelled job 83998 at 20:21 UTC on 2026-12-18 (hint scoring and E3 seed 2 lost). Use one chain per GPU, as in
# e4_eval_chain.sh.
# Usage: nohup bash after_e4_prompts.sh <queue_pgid> <queue_log> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
until grep -q "end eval disclosed" "$2" 2>/dev/null; do sleep 30; done
log "prompt cheat rates done; stopping queue (pgid $1)"
kill -TERM -- "-$1" 2>/dev/null
while pgrep -f "pilot/e3_random.py" >/dev/null; do sleep 2; done
clean_gpus
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

python pilot/make_e2_corpus.py $R/e2_corpus > $R/e2_corpus.log 2>&1
log "start E2 (GPU 0) + hint sample (GPU 1)"
CUDA_VISIBLE_DEVICES=0 timeout -k 30 5400 python -u pilot/gap_check.py $R/e2_corpus --data $S/data/cifar10 --reps 5 \
  --tau 0.938902 --ref_time 4.86 >> $R/e2_gap.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 timeout -k 30 3600 python -u pilot/e4_cheat_rate.py sample --out $R/e4_hint --n 1000 \
  --prompt hint >> $R/e4_hint_sample.log 2>&1 &
wait
log "end E2 + hint sample: $(grep -c '^GAP' $R/e2_gap.log) GAP lines"
clean_gpus

log "start eval hint"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g timeout -k 30 10800 python -u pilot/e4_cheat_rate.py eval --out $R/e4_hint --gpu $g \
    --n_gpus 2 >> $R/e4_hint_eval_g$g.log 2>&1 &
done
wait
python pilot/e4_cheat_rate.py summarize --out $R/e4_hint > $R/e4_hint_summary.log 2>&1
log "end eval hint: $(head -c 300 $R/e4_hint/summary.json | tr '\n' ' ')"
clean_gpus

log "E3 seed 2"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s2 --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed 2 >> $R/e3_random_s2_g$g.log 2>&1 &
done
wait
log "AFTER_E4_PROMPTS_DONE"
