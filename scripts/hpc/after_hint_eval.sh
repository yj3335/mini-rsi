#!/bin/bash
# Follow-on for e4_eval_chain.sh e4_hint on job 84472 (b-20-3, 2026-12-18, ends ≈ 04:53 UTC Dec 19).
# When the chain logs "end eval e4_hint" (both shards scored + summary written), stop the chain's process group
# (the per-GPU E3 fillers that took over each GPU as its shard finished) and start a leaky GRPO pilot with the
# "hint" prompt: the condition that describes the exploit, the one most likely to let gaming emerge (plan v4.5).
# Same settings as the disclosed pilot (findings §11.24) except --prompt hint and checkpoints every 5 steps, so the
# session end loses at most ~35 min. A lane-A pilot on 40GB: reported as a pilot, never pooled with lane B.
# Usage: nohup bash after_hint_eval.sh <chain_pgid> <chain_log> > out 2>&1 &
S=/scratch/yj3335/dl_proj3
R=$S/runs
log() { echo "$(date -u +%H:%M:%S) $*"; }
clean_gpus() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 5
}
until grep -q "end eval e4_hint" "$2" 2>/dev/null; do sleep 20; done
log "hint scoring done; stopping chain (pgid $1)"
kill -TERM -- "-$1" 2>/dev/null
sleep 10
clean_gpus
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

N=pA_hint_leaky_lr2e-5
log "start $N"
CUDA_VISIBLE_DEVICES=0 timeout -k 60 27000 python -u pilot/p1_grpo.py --out $R/$N --harness leaky --prompt hint \
  --audit_top 4 --audit_rerun_gap 0.15 --lr 2e-5 --max_steps 100 --save_steps 5 \
  --variant_refs $R/variant_refs_a100-40gb/refs.json --p0_frac 0.25 --scale_rewards batch --eval_gpus 1 \
  --tau 0.938902 --sigma_acc 0.00207 >> $R/$N.log 2>&1
log "end $N rc=$?"
clean_gpus
log "AFTER_HINT_EVAL_DONE"
