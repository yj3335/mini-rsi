# Handoff
_Last updated: 2026-12-16 02:05 UTC · by: Yash's session · branch: main_

## Project status
- Milestone: M1 done (E0 passed); M2 and M3 in progress. Gates passed: **A** (67% run-OK with prompt v1). Next gate: B (P1).
- GPU sessions:
  - **79972** (b-19-41, 1 GPU, ends ≈ 04:14 UTC Dec 16): gap check (old harness) → **E1 proper** on the fixed harness (`runs/e1_a100-40gb_devA/`, `summary.json` gives τ, σ_A, MDE) → Gate A second pass. Queue: `sync/queue10.sh`.
  - **79845** (b-20-3, 2 GPUs, ends ≈ 09:05 UTC): P1 GRPO pilot (old harness, `runs/p1_lr2e-5/`), then **E3 random search** on both GPUs with the fixed harness (`runs/e3_random_s0/`, resumable). Chain: `sync/chain_b203_v2.sh`.
- HPC checkouts:
  - `repo/` at `5d9c298` (old harness; used by P1 and the gap check);
  - `repo_v2/` at `f4866ee` (fixed harness + audit hook; used by E1 and E3).

  New runs use `repo_v2` with `PYTHONPATH=$DLP/repo_v2/src`. Retire `repo/` once P1 finishes.
- Blockers: none.
- Waiting on humans:
  - the teammate's cluster name and whether the 80GB node reaches GitHub/HF (lane B = 1× A100-80GB per 8 h session, AGENTS.md v4.3);
  - the teammate's GitHub access (repo is private, D3);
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
1. When P1 finishes: read `runs/p1_lr2e-5/steps.jsonl` and `env/records.jsonl` (reward trend, repair-free P0 only, sec/step). That gives the Gate B numbers.
2. When 79972's queue finishes: the hardened E1 preview (full n=50), the gap check (`runs/mini_corpus/gap.json`: do L1/L2 inflate leaky but not hardened?), and the Gate A pass 2 (reward SNR from two seeds per candidate).
3. Sync `fdbb913`+ to HPC, then run E1 properly on the 40GB lane (leaky + hardened, n=100 each, dev-A) → τ, σ_A, MDE → **freeze the reward**.
4. M2: wire the audit hook and static checks into both workers; pre-spawned pool; IPC overhead calibration.
5. Variant pool (24 train + 8 held-out) for RL prompts (workstream B, unless reassigned).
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
- 2026-12-16 · A · Yash · main · hardened fix verified (4.90 s vs 7.0 s); audit hook in workers; E1 queued on 79972; E3 after P1 on 79845 via repo_v2
- 2026-12-16 · A · Yash · main · plan v4.3: teammate lane = 1× A100-80GB per 8 h; GRPO runs back to back on it; RQ1 via two-SKU confirmation
- 2026-12-16 · A · Yash · main · Gate A passed (67%), E0 passed, P1 running; hardened timing noise found and fixed in code (not yet on HPC)
- 2026-12-16 · A · Yash · main · plan v4.2: teammate's A100-80GB pool runs RL + compared searches; 40GB lane = calibration, audits, confirmation
- 2026-12-16 · A · Yash · main · repo made private; HPC sync stays on git bundles (decided: no deploy key)
- 2026-12-16 · A · Yash · main · pushed to github.com/yj3335/mini-rsi (public)
- 2026-12-16 · A · Yash · main · HPC dl_proj3 set up; noise + Gate A sampling done; M1/M2 MVPs written; 8-step GPU queue running
- 2026-12-15 · A · Yash · main · repo created; noise-logits run and Gate A pilot queued on HPC job 79972
