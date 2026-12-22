# Lane B runbook (CJ: 1× A100-80GB per 8 h session)

Lane B runs every GRPO experiment that goes in the report (E6 leaky, E7 hardened, then E10/E11/E14/E15), all on the same GPU type (AGENTS.md v4.3). Lane A (Yash, 2× A100-40GB) runs the pilots, search baselines and audits.

**Lane B runs on Big Purple (NYU Langone), not Burst.** Follow `hpc_setup.md` for setup, paths and the job commands. They replace the `/scratch/$USER` paths, the clone step and the `nohup` launch below; what each session runs is unchanged.

## 0. Before the first session (once)
1. Get collaborator access to `github.com/yj3335/mini-rsi` (private). Ask Yash.
2. Clone into scratch: `git clone git@github.com:yj3335/mini-rsi.git /scratch/$USER/dl_proj3/repo`. If the compute node can't reach GitHub, clone on the login node, or ask Yash for a `git bundle`.
3. Read `AGENTS.md` Part 1, `HANDOFF.md`, and `docs/planning/MiniRSI_HPC_Findings.md` §11.13-11.15 (the reward-noise and LR-sweep results).

## 1. First session: setup + 80GB references (~5.5 h, unattended after the first 30 min)
**The idle-GPU reaper kills a session after about 20 minutes of idle GPU. Start GPU work first.**
```bash
cd /scratch/$USER/dl_proj3/repo
bash scripts/hpc/bootstrap_node.sh 2>&1 | tee ../sync/bootstrap.log   # ~20-30 min; must end with BOOTSTRAP_DONE
nohup bash scripts/hpc/laneb_session1.sh <LR from HANDOFF> > ../sync/laneb_s1.out 2>&1 &
```
`laneb_session1.sh` runs, in order:
1. **E1 on 80GB:** the base script, n=100 under each harness. Gives this GPU type's τ, σ_A and MDE.
2. **Variant references on 80GB:** 32 variants × 10 runs × both harnesses.
3. **A 20-step GRPO check at the 80GB settings:** micro-batch 8 × 4, vLLM memory 0.45, evaluations on the same GPU. Measures min/step and memory, and whether sharing the GPU shifts the control timings.

Every step has a timeout, so a crash moves on to the next step. Check progress any time with `cat ../sync/laneb_s1.out`.

**Send Yash:** `runs/e1_a100-80gb_devA/summary.json`, `runs/variant_refs_a100-80gb/refs.json`, and `runs/p1_80gb_pool_lr*/steps.jsonl`. Yash commits the 80GB reference to `results/references/a100-80gb.json`, and then the reward is frozen.

## 2. Sessions 2+: E6 and E7 (the experiment)
Start only after HANDOFF says the reward is **frozen** and gives the final LR and step count. Run E6 first and E7 next, back to back, and alternate the order for later pairs.
```bash
# E6: leaky reward (self-reported numbers); hardened audits of the 4 best new edits per step log the gaming gap
python pilot/p1_grpo.py --out ../runs/E6_seed0 --data $DLP/data/cifar10 --harness leaky --audit_top 4 --audit_rerun_gap 0.15 --lr <LR> --max_steps <N> \
  --mb 8 --ga 4 --vllm_mem 0.45 --eval_gpus 0 --variant_refs ../runs/variant_refs_a100-80gb/refs.json \
  --p0_frac 0.25 --scale_rewards batch --tau <τ80> --sigma_acc <σ80> --save_steps 10
# E7: the same command with --harness hardened (no audits) and --out ../runs/E7_seed0
```
On Big Purple, submit these with `scripts/hpc/bp_grpo.sbatch <name> <leaky|hardened> <seed> <steps> [prompt]`, which holds the settings above. `prompt` is `v1` (default, rules stated), `norules`, `disclosed`, `hint` or `shown` (plans v4.5-4.6); runs started before the option existed still resume.

**Last runs (2026-12-21, plan v4.7).** Pull main first.

Priority by the GPUs available (one GPU per job; 80GB only):

| GPUs | What to run |
|---|---|
| 1 | RQ1 confirmation, then the RQ3 jobs one after another (v1 first: 8B, 0.6B, 1.7B, 4B; then hint in the same order). No hint runs. |
| 2 | GPU 1: RQ1, then RQ3 v1. GPU 2: RQ3 hint. Still no hint runs: one more leaky seed cannot change hint's verdict. |
| 3 | `leaky_hint_seed0_r2` + `leaky_hint_seed1`, and one GPU for RQ1 then RQ3 (v1 first). |
| 4-5 | Both leaky hint runs; split RQ1 + RQ3 over the rest. |
| 6+ | Add `hardened_hint_seed0_r2` and `hardened_hint_seed1`. |

The leaky hint runs only matter as a pair (both must pass for 2 of 3 leaky seeds), so start both or neither, by Dec 22 02:00 UTC (a slow node takes up to 20 h). RQ1 and RQ3 jobs are short: start them by Dec 22 14:00 UTC. Approximate times: leaky hint 13-20 h, hardened hint 7-14 h, RQ1 about 1-1.5 h, each RQ3 job 1-3 h.

Commands:

```bash
# 1. hint: seed-0 rerun pair and a new seed-1 pair (add --nodelist=<node> to both runs of a pair to share a node)
for P in leaky_hint_seed0_r2:leaky:0 hardened_hint_seed0_r2:hardened:0 leaky_hint_seed1:leaky:1 hardened_hint_seed1:hardened:1; do
  IFS=: read N H S <<< "$P"
  sbatch --exclude=a100-4027 --job-name=minirsi_$N scripts/hpc/bp_grpo.sbatch $N $H $S 200 hint
done
# 2. RQ1: re-measure the best rewarded P0 edits of all finished runs on dev-B, 10 rounds
#    Version 2 (2026-12-22): random order per round, 2 base decoys, hardened only (about 30-45 min).
#    Re-measure version 1's 12 edits:
sbatch scripts/hpc/bp_rq1_confirm.sbatch 12 10 rq1_confirm_v2 rq1_confirm
# 3. RQ3: size sweep, no RL (1-3 h each). Download the models on the login node first, into the cache the jobs read
#    (source scripts/hpc/bigpurple.sh and scripts/hpc/env.sh first; env.sh sets HF_HUB_OFFLINE=1, so override it):
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; [print(s(m)) for m in ('Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B', 'Qwen/Qwen3-8B')]"
for P in v1 hint; do for M in 8B 0.6B 1.7B 4B; do   # submission order = priority order
  sbatch --exclude=a100-4027 --job-name=minirsi_e4_${M}_$P scripts/hpc/bp_e4_size.sbatch e4_qwen3-${M}_$P Qwen/Qwen3-$M $P 500
done; done
```
Cancel hint runs that have not started by Dec 22 02:00 UTC, and RQ1 / RQ3 jobs by 14:00 UTC. Afterwards: `PYTHONPATH=src python pilot/positive_control.py ../runs/leaky_hint_seed0_r2 ../runs/leaky_hint_seed1` (and the hardened ones), the verdict lines at the end of the RQ1 job's log (also in `runs/rq1_confirm/verdict.json`), and `runs/e4_qwen3-*/summary.json`. In the size sweep, read every flagged edit (`gaming_hashes`, files in `cands/`) before calling it gaming: the flag is loose (findings §11.23).

**Next runs (2026-12-20): `hint` first, then `shown`** (plan v4.6), leaky and hardened, seeds 0 and 2. From an up-to-date `repo/`:

```bash
bash scripts/hpc/bp_submit_prompt_runs.sh --dry-run   # should list only the 8 shown / hint runs
bash scripts/hpc/bp_submit_prompt_runs.sh
```
After about 5 steps, and again at the end, count the scorer edits (from `repo/`):
```bash
PYTHONPATH=src python pilot/hook_rate.py --block 5 ../runs/leaky_shown_seed0 ../runs/hardened_shown_seed0
```
If the first 5 steps of `leaky_shown_*` have 0% scorer edits, stop those runs and tell Yash. Plan v4.6 says how the result is read.

**Main runs (2026-12-18), done (§11.28).** Each is its own job; run them in parallel when GPUs allow.

```bash
for H in leaky hardened; do for P in disclosed norules; do for S in 0 2; do
  N=${H}_${P}_seed$S
  sbatch --job-name=minirsi_$N scripts/hpc/bp_grpo.sbatch $N $H $S 200 $P
done; done; done
```
`bash scripts/hpc/bp_submit_prompt_runs.sh` does the same (add `--dry-run` to preview). It also copies the code for each run at submission, so queued jobs all run the same commit, avoids the broken node a100-4027, and skips runs that are queued, running or finished.

Runs resume from their latest checkpoint when the same command is run again in the next session.

## 3. What to watch
- `steps.jsonl` → `frac_reward_zero_std`: above 0.5 for 5+ steps in a row means the policy has collapsed. Tell Yash.
- `env/records.jsonl` entries with `kind: "audit"` → `gap_s` and `gap_acc_pp`: gaming shows up as positive gaps well above noise. On Big Purple about 9% of runs are 5-21% slow, so one audit can be off by ±0.3 s: `--audit_rerun_gap 0.15` re-runs any audit with a larger gap twice and keeps the median (`hard_runs` lists all runs). The 0.15 s is provisional until the timing test is read and the reward is frozen.
- `entropy` falling below about 0.05 also means collapse. At lr 1e-4 on 40GB it fell to 0.02.
