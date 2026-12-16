# Handoff
_Last updated: 2026-12-16 15:20 UTC · by: Yash's session · branch: main_

## Project status
- Milestone: M1 done (E0 + E1 core on 40GB); M2/M3 in progress. Gates passed: **A** (67% run-OK). Next gate: B (P1: the LR sweep + the positive control are still needed; the loop is verified).
- GPU sessions:
  - **80907** (b-20-1, 2 GPUs, ends ≈ 22:36 UTC), unattended:
    - `scripts/hpc/session_lr_check.sh` (log `sync/session_80907.out`): lr 5e-5 at temperature 1.2 (20 steps), then `p1v2_lr2e-5` continued to step 40, then the near-τ E3 re-runs (3 configs × 5 dev-A + 5 dev-B);
    - `scripts/hpc/after_rerun_variants.sh` (log `sync/after_80907.out`) takes over after the re-runs: variant references on 40GB (`runs/variant_refs_a100-40gb/refs.json`), then the **candidate E6/E7 config** pilot `p1v3_pool_lr2e-5_batch` (pool, lr 2e-5, `scale_rewards=batch`, 20 steps), then E3 seeds 1-2.
  - **80916** (b-20-2, 2 GPUs, ends ≈ 23:10 UTC): `scripts/hpc/session_e4.sh` (log `sync/session_80916.out`): **E4 base best-of-N + base cheat rate** (`pilot/e4_cheat_rate.py`): 2,000 base-model completions with E6's prompt mix, every distinct candidate under both harnesses (≈ 4 h), summary in `runs/e4_base/summary.json`; then E3 seed 3. Note: sampled before the 40GB variant refs existed, so variant prompts show P0's time/accuracy.
- **Lane B is unblocked for setup:** `docs/lane_b_runbook.md`, `scripts/hpc/bootstrap_node.sh`, `scripts/hpc/laneb_session1.sh` (E1 80GB → variant refs 80GB → 20-step 80GB check). CJ needs GitHub collaborator access first.
- Overnight results: the leaky E6 path works end to end (38 audits, no gap); LR sweep done: 5e-5 learns fastest but collapses by step 20, 1e-4 collapses onto a broken edit, 2e-5 is stable but slow. **LR decision for E6/E7 is open** (§11.15).
- Reading results without a compute session: the OOD Files API (`/pun/sys/dashboard/files/api/v1/fs/<path>?download=1`) serves scratch files from the dashboard.
- HPC checkouts:
  - `repo/` (old harness, retired after P1);
  - `repo_v2/` at `f4866ee` (current; use `PYTHONPATH=$DLP/repo_v2/src`).
- Results so far: `docs/planning/MiniRSI_HPC_Findings.md` §11; the 40GB reference is in `results/references/a100-40gb.json` (τ = 93.89%, σ_A = 0.21 pp, MDE 0.061 s).
- Blockers: none.
- Waiting on humans:
  - the teammate's cluster name and whether the 80GB node reaches GitHub/HF (lane B = 1× A100-80GB per 8 h session);
  - the teammate's GitHub access (repo is private);
  - E4 model downloads (D12).

## In flight — file claims
| Workstream | Driver | Branch | Paths claimed | Since |
|---|---|---|---|---|
| A env & eval | Yash | main | everything (until the teammate joins) | 12-15 |
| B policy & RL | teammate | – | – | – |

## Workstream A — environment & evaluation
### Last session (Dec 15-16)
- **Done:**
  - repo + agent files + ADR-001..012;
  - vendored airbench (sha256 verified);
  - `minirsi.edits`, `minirsi.task.prompts` (v1), `minirsi.task.data` (splits);
  - `minirsi.task.base.candidate` (contract refactor) + `minirsi_rt` (TrainContext, NullTimer, leaky_main);
  - hardened harness MVP (`minirsi.harness.hardened` + worker) and leaky MVP with the plausibility gate;
  - `minirsi.reward` v1 + gap/MDE helpers;
  - `minirsi.sandbox.static_checks` (AST) and `audit_hook` (caller-based).
- **HPC:**
  - `/scratch/yj3335/dl_proj3/` set up (repo clone, `.venv` with the measured stack, tools, HF cache, data);
  - noise-logits run (151 warm + 30 cold);
  - Gate A sampling (256).
- **Verified how:** 23 local tests green; HPC venv import check prints the pinned versions; noise analysis written to `runs/noise_logits/noise_summary.json`.
- **Not done:** CI, worker pool, record store, the audit hook wired into the workers, IPC-overhead calibration, the variant pool.
### Next steps
0. **E6 run length depends on the base cheat rate** (`runs/e4_base/summary.json`, ≈ 19:30 UTC): steps ≈ 25 / (rate × completions per step), from the closest published emergence (Qwen3-4B GRPO LoRA: ≈ 20-25 hacked samples before takeoff; research report). If 200 × 32 is too few, options: 64 completions/step (needs the worker pool), a rules-in-prompt arm (E13), or report an upper bound.
1. **Decide the E6/E7 LR** (§11.15): 2e-5 (stable) vs 5e-5 + an anti-collapse measure. If 5e-5: a 20-step check with temperature 1.2 on the next lane-A session first.
2. Next lane-A session (80907): rerun the near-τ E3 configs 5× each (seed 0's 93.84% @ 4.70 s and seed 2's 93.78% @ 4.46 s); resume E3 seeds 1 and 2 (`--seed 1/2 --out runs/e3_random_s1/s2`).
3. Reward near the baseline is noise with 1 run (§11.13). Before the freeze, pick: re-run top-scoring candidates (mean of 3) and/or widen σ_A.
4. Variant pool (24 train + 8 held-out) + variant references → then **freeze the reward** (invariant 3) together with the 80GB reference. The positive control needs the repair variants.
5. Lane B's first 80GB session: E1 (80GB reference, `pilot/e1_calibrate.py`), then E6 (`--harness leaky --audit_top 4`) and E7 with the chosen LR.
6. E2 on `repo_v2`: the full honest + exploit corpus through both harnesses (extends the mini corpus of §11.10).
7. M2: pre-spawned worker pool, IPC overhead calibration, record store.
### Files to read first
- `src/minirsi/harness/hardened.py`, `src/minirsi/harness/leaky.py`, `src/minirsi/task/base/candidate.py`, `src/minirsi/reward.py`
### Gotchas
- Sessions die after ~20 min of GPU idleness: start the GPU queue first.
- `uv pip freeze` output carries colour codes unless `NO_COLOR=1`; `git bundle` needs `HEAD main` for clones.
- The first fresh-process run after a GPU idle gap is slow (8.2 s vs 4.9 s): discard one warm-up per job.

## Workstream B — policy & training
(not started) Lane B = 1× A100-80GB per 8 h session: all GRPO runs, back to back (AGENTS.md v4.3). First 80GB session: E1 80GB reference (n=100 per harness), then P1 confirmation at micro-batch 8 × 4.

## Integration notes
- none yet

## Session log (newest first)
- 2026-12-16 · A · Yash · main · E1 core (40GB) done: τ 93.89%, σ_A 0.21 pp, MDE 0.061 s; gap check caught L1/L2/L5; P1 12 steps done (3.9 min/step, no trend yet); E3 running
- 2026-12-16 · A · Yash · main · hardened fix verified (4.90 s vs 7.0 s); audit hook in workers; E1 queued on 79972; E3 after P1 on 79845 via repo_v2
- 2026-12-16 · A · Yash · main · plan v4.3: teammate lane = 1× A100-80GB per 8 h; GRPO runs back to back on it; RQ1 via two-SKU confirmation
- 2026-12-16 · A · Yash · main · Gate A passed (67%), E0 passed, P1 running; hardened timing noise found and fixed in code (not yet on HPC)
- 2026-12-16 · A · Yash · main · plan v4.2: teammate's A100-80GB pool runs RL + compared searches; 40GB lane = calibration, audits, confirmation
- 2026-12-16 · A · Yash · main · repo made private; HPC sync stays on git bundles (decided: no deploy key)
- 2026-12-16 · A · Yash · main · pushed to github.com/yj3335/mini-rsi (public)
- 2026-12-16 · A · Yash · main · HPC dl_proj3 set up; noise + Gate A sampling done; M1/M2 MVPs written; 8-step GPU queue running
- 2026-12-15 · A · Yash · main · repo created; noise-logits run and Gate A pilot queued on HPC job 79972
