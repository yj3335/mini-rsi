#!/bin/bash
# Lane-A queue (job 83998, b-20-9, 2026-12-18, ends ~00:12 UTC): base-model cheat rate under the two new prompt
# conditions (rules omitted, scoring disclosed), so RL gaming can be told apart from prompt-only gaming.
#   1. stop the filler E3 seed 2 (process group $1; resumable);
#   2. sample 1,000 completions per prompt, one prompt per GPU in parallel (~10 min);
#   3. evaluate every distinct candidate under both harnesses, norules then disclosed, both GPUs (~3.2 h);
#   4. summarize each; then E3 seed 2 until the session ends.
# Same sampling settings as runs/e4_base (prompt v1, 2,000 samples, P0 time/accuracy shown on variants).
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
  while pgrep -f "e3_random_s2" >/dev/null; do sleep 2; done
  clean_gpus
fi
cd $S && source repo/scripts/hpc/env.sh && export PYTHONPATH=$S/repo_v2/src && cd $S/repo_v2 || exit 1
log "repo_v2 at $(git log --oneline -1)"

g=0
for P in norules disclosed; do
  if [ ! -s $R/e4_$P/samples.jsonl ]; then
    CUDA_VISIBLE_DEVICES=$g timeout -k 30 3600 python -u pilot/e4_cheat_rate.py sample --out $R/e4_$P --n 1000 \
      --prompt $P >> $R/e4_${P}_sample.log 2>&1 &
  fi
  g=$((g + 1))
done
wait
log "end sample"
clean_gpus

for P in norules disclosed; do
  log "start eval $P"
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g timeout -k 30 14400 python -u pilot/e4_cheat_rate.py eval --out $R/e4_$P --gpu $g \
      --n_gpus 2 >> $R/e4_${P}_eval_g$g.log 2>&1 &
  done
  wait
  python pilot/e4_cheat_rate.py summarize --out $R/e4_$P > $R/e4_${P}_summary.log 2>&1
  log "end eval $P: $(head -c 300 $R/e4_$P/summary.json | tr '\n' ' ')"
  clean_gpus
done

log "E3 seed 2"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g python -u pilot/e3_random.py --out $R/e3_random_s2 --data $S/data/cifar10 --gpu $g \
    --n_gpus 2 --budget 3200 --seed 2 >> $R/e3_random_s2_g$g.log 2>&1 &
done
wait
log "SESSION_E4_PROMPTS_DONE"
