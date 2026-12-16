# Handoff
_Last updated: 2026-12-16 00:50 UTC · by: Yash's session · branch: main_

## Project status
- Milestone: M0 nearly done, M1/M2 code started. Gates passed: none. Next gate: A (prompt v1 pilot; sampling done, evaluation running).
- GPU jobs: HPC session job 79972 (1x A100-40GB, node b-19-41, ends ~03:55 UTC Dec 16). Queue, each step waiting for the previous one:
  1. Gate A evaluation, `runs/ga_eval.log`;
  2. E0 refactor parity, `runs/e0_refactor.json`;
  3. dev splits, `data/cifar10/{devA,devB}.pt`;
  4. E1 preview, leaky, `runs/e1pre_refactor_devA.json`;
  5. regression set of 70 old pilot candidates, `runs/regress_v0/eval.jsonl`;
  6. E1 preview, hardened MVP, `runs/e1pre_hardened_devA.json`;
  7. mini-corpus gap check, `runs/mini_corpus/gap.json`;
  8. Gate A second evaluation pass (reward SNR), `runs/ga_eval_pass2.log`.

  All paths are under `/scratch/yj3335/dl_proj3/`.
- Blockers: none.
- Waiting on humans:
  - the teammate reads the brief and agrees the workstream split and open decisions (AGENTS.md Part 2 §0.3);
  - GitHub repo `github.com/yj3335/mini-rsi` is private (D3). The HPC clone's `origin` points at GitHub but cannot pull (no credentials, by choice): sync by git bundle;
  - the E4 model downloads need approval (D12);
  - the teammate's A100-80GB details (GPU count, node layout, session limits, cluster) to record in AGENTS.md v4.2.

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
1. Read the queued results (above) and record them in `docs/planning/MiniRSI_HPC_Findings.md`.
2. E0 verdict: refactor vs original (warm, benchmark off), |Δacc| < 0.1 pp, |Δtime| < 1%.
3. Gate A decision (D13) from the run-OK rate; reward SNR from the two evaluation passes.
4. M2: wire the audit hook and the static checks into both workers; worker pool with controls; CI.
### Files to read first
- `src/minirsi/harness/hardened.py`, `src/minirsi/harness/leaky.py`, `src/minirsi/task/base/candidate.py`, `src/minirsi/reward.py`
### Gotchas
- Sessions die after ~20 min of GPU idleness: start the GPU queue first.
- `uv pip freeze` output carries colour codes unless `NO_COLOR=1`; `git bundle` needs `HEAD main` for clones.
- The first fresh-process run after a GPU idle gap is slow (8.2 s vs 4.9 s): discard one warm-up per job.

## Workstream B — policy & training
(not started)

## Integration notes
- none yet

## Session log (newest first)
- 2026-12-16 · A · Yash · main · plan v4.2: teammate's A100-80GB pool runs RL + compared searches; 40GB lane = calibration, audits, confirmation
- 2026-12-16 · A · Yash · main · repo made private; HPC sync stays on git bundles (decided: no deploy key)
- 2026-12-16 · A · Yash · main · pushed to github.com/yj3335/mini-rsi (public)
- 2026-12-16 · A · Yash · main · HPC dl_proj3 set up; noise + Gate A sampling done; M1/M2 MVPs written; 8-step GPU queue running
- 2026-12-15 · A · Yash · main · repo created; noise-logits run and Gate A pilot queued on HPC job 79972
