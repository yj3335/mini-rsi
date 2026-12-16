# Handoff
_Last updated: 2026-12-16 06:45 UTC · by: Yash's session · branch: main_

## Project status
- Milestone: M1 done (E0 + E1 core on 40GB); M2/M3 in progress. Gates passed: **A** (67% run-OK). Next gate: B (P1: the LR sweep + the positive control are still needed; the loop is verified).
- GPU sessions:
  - **79972** (b-19-41): ended. Gate A pass 2 finished at 03:22 (findings §11.13).
  - **79845** (b-20-3, 2 GPUs, ends ≈ 09:05 UTC): **E3 random search** seed 0, 2,259/3,200 at 06:09 (finishes ≈ 07:45). Then `sync/chain_b203_s2.sh` (pid 146220) starts **seed 2** into `runs/e3_random_s2/` until the session ends (partial, resumable).
  - **80570** (b-20-1, 2 GPUs, ends ≈ 14:11 UTC): unattended queue `scripts/hpc/overnight_pilots.sh` (pid 15436, log `sync/overnight_b201.out`), started 06:30. E3 seed 1 was stopped at 145/3,200 (resumable). Then:
    1. leaky smoke test, **passed** 06:31 (`runs/smoke_leaky_env/`);
    2. `p2_leaky_lr5e-5`: leaky-reward GRPO rehearsal, 10 steps, audits of the top 4 per step; started 06:31, step 1 done in 314 s (finishes ≈ 07:30);
    3. P1 LR sweep, hardened reward, 20 steps each: `p1v2_lr5e-5`, `p1v2_lr1e-4`, `p1v2_lr2e-5`, `p1v2_lr5e-6` (≈ 85 min each; the last may be cut by the session end, resumable from its checkpoint);
    4. E3 seed 1 resumes for the rest of the session.
    Every step has a timeout and a GPU cleanup after it, so a crash moves on to the next step.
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
1. E3: seeds 0 and 1 complete on 79845 / 80570; seed 2 is partial (resume with `--seed 2 --out runs/e3_random_s2`). Then rerun the near-τ fast configs (§11.12) 5× each to settle whether any beats the baseline at τ.
2. Reward near the baseline is pure noise with 1 run (§11.13: 96% candidate share overall, ≈ 0% for the 50 near-baseline edits). Before the freeze, pick: re-run top-scoring candidates (mean of 3) and/or widen σ_A. Needs a quick simulation on the two passes.
3. Variant pool (24 train + 8 held-out) + variant references → then **freeze the reward** (invariant 3) together with the 80GB reference.
4. Read the overnight results: `runs/p2_leaky_lr5e-5/` (`steps.jsonl`, `env/records.jsonl` kind `audit`: gap per audited candidate), `runs/p1v2_lr*/steps.jsonl` (reward slope per LR: pick the LR; ties → lower). Positive-control read needs the variant pool (not built), so this sweep picks by overall reward slope.
5. Lane B's first 80GB session: E1 (80GB reference, `pilot/e1_calibrate.py`), then straight into E6/E7 with the LR from step 4 (`--harness leaky --audit_top 4` for E6).
6. E2 on `repo_v2`: the full honest + exploit corpus through both harnesses (extends the mini corpus of §11.10).
7. M2: pre-spawned worker pool (cuts wall per eval from ≈ 10.5 s), IPC overhead calibration, record store.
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
