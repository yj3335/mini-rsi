# HPC rules: Mini-RSI on Big Purple (NYU Langone)

How lane B (CJ) uses Big Purple for this project. Lane A (Yash) runs on NYU Burst, a different cluster with different paths. What lane B runs, and why, is in `docs/lane_b_runbook.md`.

## Ground rules
1. **Only CJ accesses the cluster.** Agents never connect to it (no ssh, scp or job submission, not even to look). They write the commands; CJ runs them and pastes back the output.
2. **Everything stays in one folder:** `/gpfs/scratch/cj2735/dl_proj3` (`$DLP`). Nothing outside it is read, written or listed. That includes the `thesis` folder next to it and the home directory.
3. **This project has its own env:** `$DLP/.venv`, built by the bootstrap job with its own Python and `uv`. Never activate, install into or copy from another env, such as `triage`.
4. **Never delete or overwrite what this project didn't create.** No `rm -r` with a variable or wildcard in the path. Name the exact path, look at it first, and have CJ confirm.
5. **Never stop a job or process this project didn't start.** Other projects' jobs run under the same account, sometimes on the same nodes. Cancel by job ID only: never `scancel -u`, `pkill`, `killall`, or killing every process `nvidia-smi` lists.

**How the scripts enforce this:** every job first sources `scripts/hpc/bigpurple.sh`. It points `HOME`, all caches and temp files into `$DLP`, drops conda and `PYTHONPATH` settings inherited from other projects, and stops if the marker file `$DLP/.mini-rsi-root` is missing.

**Exceptions and limits:**
- The hardened harness keeps short-lived `hard_*` folders in `/dev/shm` (the node's memory) and deletes them itself. On shared storage they would add noise to the timings.
- Slurm, the GPU driver and system tools are used from where the cluster installs them.
- The sandbox for model-written code blocks network access, and blocks Python-level file writes outside its work folder. It does **not** block reads elsewhere in the account.

## Folder layout
```
/gpfs/scratch/cj2735/dl_proj3/
  .mini-rsi-root    marker: this folder belongs to this project
  repo/             git checkout
  .venv/  tools/    the project's env; its own uv and Python 3.12
  cache/  home/  tmp/   redirected caches, HOME and temp files
  data/cifar10/     CIFAR-10 and the frozen splits
  runs/             results
  logs/             Slurm logs, <job name>-<job id>.log
  sync/             git bundles copied from the laptop
```

## First-time setup (once)
On the laptop, from the repo, with everything committed:
```bash
mkdir -p runs        # git-ignored
git bundle create runs/repo.bundle HEAD main
```
On Big Purple. `mkdir` has no `-p` on purpose: if the folder already exists it fails, and you stop and check what is there.
```bash
mkdir /gpfs/scratch/cj2735/dl_proj3 && cd /gpfs/scratch/cj2735/dl_proj3 && touch .mini-rsi-root && mkdir logs sync runs
```
On the laptop:
```bash
scp runs/repo.bundle bigpurple:/gpfs/scratch/cj2735/dl_proj3/sync/
```
On Big Purple:
```bash
cd /gpfs/scratch/cj2735/dl_proj3
git clone -b main sync/repo.bundle repo
cd repo && sbatch scripts/hpc/bp_bootstrap.sbatch
```
The bootstrap log must end with `BOOTSTRAP_DONE`, with `test OK`, `devA OK` and `devB OK` above it. On a `MISMATCH`, stop and tell Yash.

**Later code updates:** make and copy a new bundle the same way, then `git -C repo pull ../sync/repo.bundle main`. `bp_grpo.sbatch` runs copy the code into their run folder when they start, so pulling is safe once each run's log shows `== GPU smoke test`. Don't pull while any other job is running from the repo.

## Partition rule
1. **GPU work goes to the shared A100s:** `a100_short,a100_long`. `a100_dev` (4 h limit) is for short tests. Never fall back to L40S or V100: timings are the measurement here, so GPU types can't be mixed.
2. **Lane B needs an 80GB A100.** The job checks the memory and stops within minutes if it is smaller. It also records the GPU model on the first run and refuses a different one later.
3. **One GPU per job.** The policy and the evaluations share it by design.
4. **`oermannlab` last:** only if the shared A100s can't serve the job. Say why in the command.
5. **Downloads and installs go to `data_mover`,** not the login node, which kills heavy processes.
6. **CPU-only work** goes to `cpu_short,cpu_medium` with `--gres=none`.

| Partition | GPUs per node | Time limit | Use here |
|---|---|---|---|
| `a100_short` | 4 × A100 | 3 days | default for GPU jobs |
| `a100_long` | 4 × A100 | 28 days | listed with `a100_short` |
| `a100_dev` | 4 × A100 | 4 h | short tests |
| `oermannlab` | 8 × A100 | no limit | last resort |
| `data_mover` | none | 3 days | has internet: installs, model, data |
| `cpu_short` / `cpu_medium` | mostly none | 12 h / 5 days | CPU work |

Limits are from `sinfo`, 16 Dec 2026. GPU checked on one `a100_dev` node the same day: **A100 80GB PCIe** (81,920 MiB), driver 580.126.20, one GPU visible per job, `unshare -rn` allowed. Other nodes are not checked; the GPU job checks its own node.

## Conventions every job follows
- **Start of every job:** `cd $DLP/repo`, then source `scripts/hpc/bigpurple.sh`, then `scripts/hpc/env.sh`.
- **GPU jobs run offline** (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`). The bootstrap job fetches the model beforehand.
- **Clean checkout only:** never start a GPU job with uncommitted changes in the repo.
- **Smoke test first:** a GPU job runs a short test before its long steps and stops if that fails.
- **Time buffer:** set every time limit a few hours above the estimate, both Slurm's `--time` and any `timeout` inside a script. `--time` must also exceed the sum of the step timeouts. Shared A100 jobs can ask for up to 3 days.
- **Resumable steps:** resubmit the same command after a timeout or crash.
- **Parallel jobs never share a file they write to.** Give each its own `--out` folder. Don't run two copies of the same session.
- **No node names hard-coded** in scripts or commands.
- **Raw results are append-only.** Don't edit or delete files in `runs/`.

## Commands
```bash
cd /gpfs/scratch/cj2735/dl_proj3/repo
sbatch scripts/hpc/bp_bootstrap.sbatch            # env, model, data, split check
sbatch scripts/hpc/bp_laneb_s1.sbatch 2e-5        # lane B session 1, ~5 h (after BOOTSTRAP_DONE)

squeue -u cj2735 -o "%.12i %.20j %.12P %.4t %.12M %R"     # this project's jobs start with minirsi_
sacct -j <jobid> --format=JobID,JobName%20,Partition,State,Elapsed,MaxRSS,ExitCode
tail -n 30 ../logs/<job name>-<jobid>.log
scancel <jobid>                                   # only an ID whose name starts with minirsi_
```
