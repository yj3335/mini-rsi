#!/bin/bash
# Lane B (CJ), first 80GB session: everything E6/E7 need that is specific to the 80GB SKU. Unattended, ~5 h.
# Run after scripts/hpc/bootstrap_node.sh printed BOOTSTRAP_DONE. Start it FIRST in the session (idle-GPU kill).
#   1. E1 on 80GB: base under both harnesses, n=100 each -> τ, σ_A, MDE for this SKU (~40 min);
#   2. variant references on 80GB: 32 variants x 10 runs x both harnesses (~2.5 h on one GPU);
#   3. P1 confirmation at the 80GB settings (micro-batch 8 x 4, vLLM 0.45, evaluations on the same GPU),
#      20 steps with the pool: measures min/step, memory and whether the shared GPU skews the controls.
# Usage: nohup bash scripts/hpc/laneb_session1.sh <lr> > $DLP/sync/laneb_s1.out 2>&1 &   (lr: from HANDOFF)
LR=${1:-2e-5}
DLP=${DLP:-/scratch/$USER/dl_proj3}
R=$DLP/runs
D=$DLP/data/cifar10
log() { echo "$(date -u +%H:%M:%S) $*"; }
# Kill leftover GPU processes of THIS run only. On a shared node the same user can have other jobs on the GPUs
# nvidia-smi lists, so a process must belong to our Slurm job, or (outside Slurm) carry our environment tag.
export MINIRSI_RUN_TAG=laneb_s1_$$_$(date +%s)
is_ours() {
  if [ -n "$SLURM_JOB_ID" ]; then
    grep -qE "job_${SLURM_JOB_ID}(/|$)" /proc/$1/cgroup 2>/dev/null && return 0
  fi
  tr '\0' '\n' < /proc/$1/environ 2>/dev/null | grep -qx "MINIRSI_RUN_TAG=$MINIRSI_RUN_TAG"
}
clean_gpus() {
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    if is_ours "$p"; then kill -9 "$p" 2>/dev/null; else log "GPU process $p is not ours: left alone"; fi
  done
  sleep 5
}
cd $DLP/repo && source scripts/hpc/env.sh && export PYTHONPATH=$DLP/repo/src CUDA_VISIBLE_DEVICES=0 || exit 1
log "repo at $(git log --oneline -1); GPU $(nvidia-smi --query-gpu=name --format=csv,noheader)"

log "start E1 80GB"
timeout -k 30 5400 python -u pilot/e1_calibrate.py --data $D --out $R/e1_a100-80gb_devA --n 100 \
  >> $R/e1_a100-80gb_devA.log 2>&1
log "end E1 rc=$?"
clean_gpus

V=$R/variant_refs_a100-80gb
if grep -qs VARIANT_REFS_DONE $R/variant_refs_80gb.log && [ -s $V/refs.json ]; then
  log "variant refs already complete: skipped"  # a rerun would mix another node's controls into refs.json
else
log "start variant refs 80GB"
timeout -k 30 12600 python -u pilot/variant_refs.py --out $V --data $D --gpu 0 --n_gpus 1 --n 10 \
  >> $R/variant_refs_80gb.log 2>&1
python pilot/variant_refs.py --out $V --summarize > $R/variant_refs_80gb_summary.log 2>&1
log "end variant refs"
clean_gpus
fi

TAU=$(python -c "import json; print(json.load(open('$R/e1_a100-80gb_devA/summary.json'))['tau'])" 2>/dev/null \
  || echo 0.938902)
SIG=$(python -c "import json; print(json.load(open('$R/e1_a100-80gb_devA/summary.json'))['sigma_acc'])" 2>/dev/null \
  || echo 0.00207)
log "start P1 80GB confirmation (lr $LR, tau $TAU, sigma $SIG)"
timeout -k 60 14400 python -u pilot/p1_grpo.py --out $R/p1_80gb_pool_lr$LR --data $D --lr $LR --max_steps 20 --mb 8 --ga 4 \
  --vllm_mem 0.45 --eval_gpus 0 --variant_refs $V/refs.json --p0_frac 0.25 --scale_rewards batch \
  --tau $TAU --sigma_acc $SIG --save_steps 5 >> $R/p1_80gb_pool_lr$LR.log 2>&1
log "end P1 80GB rc=$?"
log "LANEB_S1_DONE"
