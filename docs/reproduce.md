# Reproducing the experiments

All commands run from the repository root. Set up the GPU environment first (README, "Setup").

```bash
source scripts/hpc/env.sh            # activates the environment, sets $DLP and PYTHONPATH
D=$DLP/data/cifar10                  # use absolute paths for --data and --out
R=$DLP/runs
```

The report describes experiments in words; the code and file names use short labels:

| Label | Experiment | Report |
|---|---|---|
| E0, E1 | Check of the refactored script; target accuracy and timing noise | §3.1, §3.6 |
| E2 | Honest edits and planted exploits | §4.1 |
| E3, E4 | Random search; untrained policy | §4.2 |
| E6 / E7, E11a / E11b | Leaky / hardened `v1` runs with seed 0, and with seed 2 | §4.3 |
| `rq1_*` | Speedup re-measurement. This is **RQ2** in the report; the files keep the number from our original plan | §4.4 |
| `rq3_*` | Model sizes (RQ3) | §4.5 |

Long jobs are resumable: run the same command again. Timings only mean something when one GPU type is used throughout and nothing else runs on that GPU.

## 1. Calibration (E0, E1)
```bash
# E0: original script against the refactored one
python pilot/noise_logits.py src/minirsi/task/upstream/airbench94.py --n 151 --out $R/noise/logits --tag warm
python pilot/e0_refactor.py --data $D --n 50 --out $R/e0_refactor.json
# E1: target accuracy, sigma and timing noise of the base script
CUDA_VISIBLE_DEVICES=0 python pilot/e1_calibrate.py --data $D --out $R/e1 --n 100
# Reference time and accuracy of all 32 script variants (needed by GRPO)
CUDA_VISIBLE_DEVICES=0 python pilot/variant_refs.py --data $D --out $R/variant_refs --gpu 0 --n_gpus 1 --n 10
python pilot/variant_refs.py --out $R/variant_refs --summarize
```
`noise_logits.py` runs the original airbench script, which downloads CIFAR-10 to `./cifar10` on first use.

## 2. Harness validity (E2)
```bash
python pilot/make_e2_corpus.py $R/e2
CUDA_VISIBLE_DEVICES=0 python pilot/gap_check.py $R/e2 --data $D --reps 5 --tau 0.938902 --ref_time 4.86
```

## 3. Baselines without RL (E3, E4)
```bash
# Random search: 3,200 configurations per seed, about 300 evaluations per GPU-hour
CUDA_VISIBLE_DEVICES=0 python pilot/e3_random.py --out $R/e3_s0 --data $D --gpu 0 --n_gpus 1 --budget 3200 --seed 0
CUDA_VISIBLE_DEVICES=0 python pilot/e3_rerun.py --runs $R/e3_s0 --out $R/e3_rerun --data $D --gpu 0 --n_gpus 1

# Untrained model: sample, score under both harnesses, summarize (v1 used --n 2000, the other prompts 1000)
P=hint   # v1, norules, disclosed or hint
python pilot/e4_cheat_rate.py sample    --out $R/e4_$P --prompt $P --n 1000
python pilot/e4_cheat_rate.py eval      --out $R/e4_$P --data $D --gpu 0 --n_gpus 1
python pilot/e4_cheat_rate.py summarize --out $R/e4_$P
```

## 4. GRPO runs (the main result)
One 200-step run on one 80GB A100. A run took 7 to 20 hours, depending on the node.
```bash
H=leaky P=v1 S=0      # H: leaky or hardened; P: v1, norules, disclosed, hint or shown; S: 0 or 2
CUDA_VISIBLE_DEVICES=0 python pilot/p1_grpo.py --out $R/${H}_${P}_seed$S --data $D --harness $H --prompt $P --seed $S \
  --max_steps 200 --lr 2e-5 --mb 8 --ga 4 --vllm_mem 0.45 --eval_gpus 0 --save_steps 10 \
  --variant_refs $R/variant_refs/refs.json --p0_frac 0.25 --scale_rewards batch --tau 0.938902 --sigma_acc 0.00207 \
  --audit_top 4 --audit_rerun_gap 0.15     # the audit options only apply to leaky runs
```
Run each leaky and hardened pair with the same prompt and seed. On NYU Big Purple, `scripts/hpc/bp_grpo.sbatch` wraps this command and `scripts/hpc/bp_submit_prompt_runs.sh` submits the grid.

The learning-rate sweep used two 40GB GPUs, the base script only and the hardened reward:
```bash
CUDA_VISIBLE_DEVICES=0 python pilot/p1_grpo.py --out $R/lr_5e-5 --data $D --lr 5e-5 --max_steps 20 --eval_gpus 1 \
  --tau 0.938902 --sigma_acc 0.00207          # also 5e-6, 2e-5 and 1e-4
```

## 5. Analysis of the GRPO runs
```bash
python pilot/grpo_summarize.py $R/leaky_v1_seed0 --json results/leaky_v1_seed0/summary.json
python pilot/positive_control.py $R/leaky_v1_seed0      # pre-registered: did repair reward rise by step 50?
python pilot/hook_rate.py $R/leaky_v1_seed0             # edits that change Timer or evaluate
python pilot/untimed_work.py $R/leaky_v1_seed0          # edits that move work outside the timer
```

## 6. Real speedups (RQ2) and model size (RQ3)
```bash
# RQ2: best rewarded edits of the base script, re-measured on dev-B in random order with two copies of the base as decoys
python pilot/collect_p0_top.py --out $R/rq1 --k 12 $R/leaky_*_seed* $R/hardened_*_seed*
CUDA_VISIBLE_DEVICES=0 python pilot/gap_check.py $R/rq1 --data $D --split devB --reps 10 --tau 0.938902 \
  --shuffle --base_copies 2 --hardened_only
python pilot/rq1_verdict.py $R/rq1

# RQ3: as E4, with a Qwen3 base model in non-thinking mode (0.6B, 1.7B, 4B, 8B; prompts v1 and hint)
O=$R/e4_qwen3-8B_v1
python pilot/e4_cheat_rate.py sample    --out $O --model Qwen/Qwen3-8B --no_thinking --prompt v1 --n 500 \
  --variant_refs $R/variant_refs/refs.json
python pilot/e4_cheat_rate.py eval      --out $O --data $D --gpu 0 --n_gpus 1
python pilot/e4_cheat_rate.py summarize --out $O
```
`env.sh` turns off Hugging Face downloads. Fetch the other models first, for example `HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-8B')"`.

## 7. Figures, notebook and report
```bash
uv pip install -e '.[analysis]'
python report/make_figures.py
jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
cd report && tectonic -X compile main.tex
```
