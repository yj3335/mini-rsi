# Running on NYU Big Purple (Slurm)

The GRPO runs, the speedup re-measurement (RQ2) and the model-size comparison (RQ3) ran here, one A100-80GB per job. The scripts in `scripts/hpc/bp_*` wrap the commands of [`reproduce.md`](reproduce.md) for this cluster.

## Layout
Everything lives in one folder, `$DLP` = `/gpfs/scratch/$USER/dl_proj3`. `scripts/hpc/bigpurple.sh` points `HOME`, caches and temporary files there, and stops if the marker file `.mini-rsi-root` is missing.
```
.mini-rsi-root    marker file
repo/             this repository
.venv/  tools/    Python environment, uv and Python 3.12
cache/  home/  tmp/
data/cifar10/     CIFAR-10 and the frozen splits
runs/  logs/      results and Slurm logs
```

## First-time setup
```bash
mkdir /gpfs/scratch/$USER/dl_proj3 && cd /gpfs/scratch/$USER/dl_proj3
touch .mini-rsi-root && mkdir logs sync runs
git clone https://github.com/yj3335/mini-rsi.git repo && cd repo
sbatch scripts/hpc/bp_bootstrap.sbatch          # environment, model, data; the log must end with BOOTSTRAP_DONE
sbatch scripts/hpc/bp_laneb_s1.sbatch 2e-5      # calibration, variant references and a 20-step check, about 5 h
```

## Jobs
```bash
bash scripts/hpc/bp_submit_prompt_runs.sh --dry-run      # the norules, disclosed, hint and shown grid, seeds 0 and 2
sbatch --job-name=minirsi_leaky_v1_seed0 scripts/hpc/bp_grpo.sbatch leaky_v1_seed0 leaky 0 200 v1      # one run
sbatch scripts/hpc/bp_rq1_confirm.sbatch 12 10 rq1_confirm_v2                                          # RQ2
sbatch --job-name=minirsi_e4_8B_v1 scripts/hpc/bp_e4_size.sbatch e4_qwen3-8B_v1 Qwen/Qwen3-8B v1 500   # RQ3, one cell
```
- **Resuming:** submit the same command again. A GRPO run keeps its own copy of the code and refuses changed settings.
- **GPU type:** each job checks for an A100 with 80GB and refuses a different model from the first run, because timings are the measurement.
- **Models:** compute nodes run offline. The bootstrap fetches Qwen3-4B-Instruct-2507; download the RQ3 models on a node with internet first (see `reproduce.md`).
- **Noise:** some nodes run 5-20% slow at times. The share of slow control runs is in every `summary.json`.
