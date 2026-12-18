#!/bin/bash
# Follow-on for session_disclosed_pilot.sh on job 83999 (b-20-2, ends ≈ 00:20 UTC Dec 19). When the pilot ends
# (its timeout stops it near step 67, ≈ 23:37 UTC), stop that queue (process group $1, before or during its E3 seed 1
# filler) and spend the last ~40 min on more E2 rounds: one independent corpus copy per GPU (gap_check writes
# gap.json only at the end, so the copies must not share a directory), 6 rounds each (~28 min at E2's 4.7 min/round).
# Purpose: single-run leaky-vs-hardened gaps for the honest edits and the exploits, to set E4's flag limits
# (findings §11.24: E2 so far has 5 rounds).
# Usage: nohup bash after_disclosed_pilot.sh <queue_pgid> <queue_log> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
until grep -q "end pA_disclosed" "$2" 2>/dev/null; do sleep 20; done
log "pilot ended; stopping queue (pgid $1)"
kill -TERM -- "-$1" 2>/dev/null
sleep 10
clean_gpus
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"
for g in 0 1; do
  (
    C=$R/e2_corpus_r2_g$g
    python pilot/make_e2_corpus.py $C > $C.log 2>&1
    log "GPU $g: start E2 rounds ($C)"
    CUDA_VISIBLE_DEVICES=$g timeout -k 30 2700 python -u pilot/gap_check.py $C --data $S/data/cifar10 --reps 6 \
      --tau 0.938902 --ref_time 4.86 >> $C.log 2>&1
    log "GPU $g: end E2 rounds rc=$? ($(grep -c '^GAP' $C.log) GAP lines)"
  ) &
done
wait
log "AFTER_DISCLOSED_PILOT_DONE"
