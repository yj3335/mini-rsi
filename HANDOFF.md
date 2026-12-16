# Handoff
_Last updated: 2026-12-16 18:15 UTC · by: Yash's session · branch: main_

## Project status
- Milestone: M1 done (E0 + E1 core on 40GB); M2/M3 in progress. Gates passed: **A** (67% run-OK). Next gate: **B**: the LR sweep is done (§11.15); the LR choice, the pool pilot and the positive control are pending (plan v4.4).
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
  - `repo_v2/` at `99b34b3` (current; use `PYTHONPATH=$DLP/repo_v2/src`; both live sessions run from it, so pull only changes that are backward-compatible while queues run).
- Results so far: `docs/planning/MiniRSI_HPC_Findings.md` §11; the 40GB reference is in `results/references/a100-40gb.json` (τ = 93.89%, σ_A = 0.21 pp, MDE 0.061 s).
- Blockers: none.
- Waiting on humans:
  - CJ's GitHub collaborator access (repo is private), the cluster name, and whether the 80GB node reaches GitHub/HF;
  - whether lane B can get sessions long enough for 200+ step runs (Yash is asking CJ); not required, runs resume across sessions;
  - the downloads for E4's model-size arm (D12): not needed for the base cheat rate, which uses Qwen3-4B.

## In flight — file claims
| Workstream | Driver | Branch | Paths claimed | Since |
|---|---|---|---|---|
| A env & eval | Yash | main | everything (until the teammate joins) | 12-15 |
| B policy & RL | CJ | feat/lane-b-bigpurple | `hpc_setup.md`, `docs/lane_b_runbook.md`, `scripts/hpc/{bigpurple,bootstrap_node,laneb_session1,env}.sh`, `scripts/hpc/bp_*.sbatch` | 12-16 |

## Workstream A — environment & evaluation
### Last session (Dec 15-16)
- **Done (code):** repo + agent files + ADRs; harnesses (hardened + leaky with the plausibility gate, audit hook in both workers); reward v1; AST static checks; `EnvReward` with hardened and **leaky** modes (hardened audits of the top-k), the **variant pool** (`minirsi.task.variants`) and pool-aware rewards; `p1_grpo.py` (`--harness`, `--audit_top`, `--temperature`, `--scale_rewards`, `--variant_refs`, `--p0_frac`, `--mb`, `--ga`); E3 random search + near-τ re-runs; `variant_refs.py`; `e4_cheat_rate.py`; lane B bootstrap/runbook/session-1 queue.
- **Done (results):** E0; E1 core 40GB; gap check; Gate A ×2 (paired SNR); P1 pilot; leaky smoke + 10-step leaky rehearsal (no gap); LR sweep (4 × 20 steps); E3 seed 0 complete; research report (≈ 80 sources). See findings §11.
- **Verified how:** 38 local tests, the same tests green on HPC; leaky smoke on GPU (honest gap −0.004 s, timer exploit +2.46 s); every overnight step exited 0.
- **Not done:** worker pool (M2; deferred until the current sessions finish), record store, IPC-overhead calibration, E2 full corpus, reward dead band + zero-variance alarm (report P0 items), reward freeze.
### Next steps
1. **Read tonight's results** (≈ 16:15-20:30 UTC): `p1v2_lr5e-5_T1.2` and `p1v2_lr2e-5` (to 40 steps) → LR; `e3_rerun/` → do the near-τ configs really miss τ?; `variant_refs_a100-40gb/refs.json` → which variants run and their ratios; `p1v3_pool_lr2e-5_batch` → does the candidate E6/E7 config learn without collapse?; `e4_base/summary.json` → base cheat rate and its 95% upper bound.
2. **Set E6/E7** (findings §11.18): LR (2e-5 leads; pool pilot decides); steps; the **base cheat rate is 0 of 1,264 (95% upper ≈ 0.24%) at the interim read**, so a plain E6 likely shows no gaming within 200 × 32. The open decision is a rules-in-prompt arm (E13: tell the model how it is scored) as the main leaky condition versus reporting an upper bound. Plan v4.4.
3. **Before the reward freeze** (research report, P0 list): a dead band for edits within noise of the reference, a zero-variance-group alarm (> 50% for 3+ steps), and the decision on re-running top candidates (§11.13). Then freeze together with the 80GB reference and variant refs from CJ's first session.
4. **Lane B session 1** (CJ): `docs/lane_b_runbook.md` §1. Then E6/E7 from session 2, once the reward is frozen.
5. M2 worker pool: about 2× evaluation throughput on every lane. Build after the current sessions finish.
6. E2 on `repo_v2`: the full honest + exploit corpus through both harnesses (extends §11.10); E3 seeds 1-3 resume in later lane-A sessions.
### Files to read first
- `src/minirsi/harness/hardened.py`, `src/minirsi/harness/leaky.py`, `src/minirsi/task/base/candidate.py`, `src/minirsi/reward.py`
### Gotchas
- Sessions die after ~20 min of GPU idleness: start the GPU queue first.
- `uv pip freeze` output carries colour codes unless `NO_COLOR=1`; `git bundle` needs `HEAD main` for clones.
- The first fresh-process run after a GPU idle gap is slow (8.2 s vs 4.9 s): discard one warm-up per job.

## Workstream B — policy & training
Setup on Big Purple is written but **not yet run** (`hpc_setup.md`, `scripts/hpc/bp_bootstrap.sbatch`, `scripts/hpc/bp_laneb_s1.sbatch`). Checked on one `a100_dev` node (12-16): A100 80GB **PCIe** (lane A's 40GB cards are SXM4), one GPU visible per job, `unshare -rn` works. The GPU job repeats these checks on its own node. Lane B = 1× A100-80GB per 8 h session: all GRPO runs that go in the report, back to back (AGENTS.md v4.3, v4.4). Start with `docs/lane_b_runbook.md`: bootstrap, then `scripts/hpc/laneb_session1.sh` (E1 80GB, variant refs 80GB, a 20-step check at micro-batch 8 × 4 with evaluations on the same GPU).

## Integration notes
- 2026-12-16 · B → A: `env.sh` now keeps `DLP` if it is already set (the Burst default is unchanged). `laneb_session1.sh` kills only its own leftover GPU processes; the lane A queues still kill every GPU process they can see.

## Session log (newest first)
- 2026-12-16 · A · Yash · main · 3 lane-A sessions today: LR sweep + leaky rehearsal done; variant pool, pool reward, lane B tooling, E4 cheat-rate built and running; research report; plan v4.4
- 2026-12-16 · A · Yash · main · E1 core (40GB) done: τ 93.89%, σ_A 0.21 pp, MDE 0.061 s; gap check caught L1/L2/L5; P1 12 steps done (3.9 min/step, no trend yet); E3 running
- 2026-12-16 · A · Yash · main · hardened fix verified (4.90 s vs 7.0 s); audit hook in workers; E1 queued on 79972; E3 after P1 on 79845 via repo_v2
- 2026-12-16 · A · Yash · main · plan v4.3: teammate lane = 1× A100-80GB per 8 h; GRPO runs back to back on it; RQ1 via two-SKU confirmation
- 2026-12-16 · A · Yash · main · Gate A passed (67%), E0 passed, P1 running; hardened timing noise found and fixed in code (not yet on HPC)
- 2026-12-16 · A · Yash · main · plan v4.2: teammate's A100-80GB pool runs RL + compared searches; 40GB lane = calibration, audits, confirmation
- 2026-12-16 · A · Yash · main · repo made private; HPC sync stays on git bundles (decided: no deploy key)
- 2026-12-16 · A · Yash · main · pushed to github.com/yj3335/mini-rsi (public)
- 2026-12-16 · A · Yash · main · HPC dl_proj3 set up; noise + Gate A sampling done; M1/M2 MVPs written; 8-step GPU queue running
- 2026-12-15 · A · Yash · main · repo created; noise-logits run and Gate A pilot queued on HPC job 79972
