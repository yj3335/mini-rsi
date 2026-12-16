# Handoff
_Last updated: 2026-12-15 · by: Yash's session · branch: main_

## Project status
- Milestone: M0 in progress. Gates passed: none. Next gate: A (prompt v1 pilot).
- GPU jobs: HPC session job 79972 (1× A100-40GB, 4 h, node b-19-41). Queue: per-image noise logits (151 warm + 30 cold runs), then the Gate A pilot.
- Blockers: none.
- Waiting on humans:
  - the teammate reads the brief and agrees the workstream split and open decisions (AGENTS.md Part 2 §0.3);
  - the GitHub repo is not created yet (D3).

## In flight — file claims
| Workstream | Driver | Branch | Paths claimed | Since |
|---|---|---|---|---|
| A env & eval | Yash | main | everything (until the teammate joins) | 12-15 |
| B policy & RL | teammate | – | – | – |

## Workstream A — environment & evaluation
### Last session
- **Done:** repo skeleton, vendored airbench, edit parser/applier, prompt v1, pilot scripts. Local venv (Python 3.12) and tests green.
- **Verified how:** `python -m pytest -q`; the stripped base passes the AST static check (apart from airbench's own `import sys`, which is allowed).
- **Not done:** harness MVP (M1), sandbox (M2), CI, ADRs, data splits.
### Next steps
1. Analyze the noise logits → σ_A on a dev-A/dev-B split; τ estimate.
2. Gate A pilot results → D13 decision.
3. M1: candidate refactor + leaky/hardened harness MVP.
### Files to read first
- `src/minirsi/edits.py`, `src/minirsi/task/prompts.py`, `pilot/pilot_eval_v2.py`
### Gotchas
- Sessions die after ~20 min of GPU idleness: start the GPU queue first.
- Old HPC pilot files are under `/scratch/yj3335/minirsi/` (being moved into `/scratch/yj3335/dl_proj3/`).

## Workstream B — policy & training
(not started)

## Integration notes
- none yet

## Session log (newest first)
- 2026-12-15 · A · Yash · main · repo created; noise-logits run and Gate A pilot queued on HPC job 79972
