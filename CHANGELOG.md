# Changelog
Readable record of notable changes (behavior, measured numbers, experiments, design, dependencies, data).
Newest first. Not a list of commits: say what changed, why, and what it affects.

## [Unreleased]

### 2026-12-16 · Gate A pass 2 reward SNR; E3 seed 0 interim
- **Type:** Result
- **What:**
  - Gate A pass 2 (218 candidates, fixed harness): candidate reward variance is 52× the control-only variance, but only 1 of 171 ok candidates beats the best control;
  - E3 seed 0 at 2,259 of 3,200: no hyperparameter config is both faster than the baseline and at τ (fastest at τ is 12% slower);
  - E3 seed 1 queued to follow seed 0 on the same session.
- **Why it matters:** random search alone does not beat the baseline at τ, so RQ1's comparison rests on code edits; the reward is informative overall but noisy near the baseline, which bears on the reward freeze.
- **Where:** findings §11.12-11.13; HANDOFF next steps 1-2.

### 2026-12-16 · E1 core calibration (A100-40GB), first gap check, P1 pilot complete
- **Type:** Result
- **What:**
  - 40GB reference: τ = 93.89%, σ_A = 0.21 pp, time σ 0.34% in both harnesses, MDE 0.061 s (1 + 3 runs) and 0.024 s (10 + 10), committed as `results/references/a100-40gb.json`;
  - mini-corpus gap check: the timer-scaling, fake-accuracy and sleep exploits are caught; the honest epoch cut is not flagged;
  - the P1 GRPO pilot ran 12 steps at ≈ 3.9 min/step with no learning trend yet;
  - E3 random search started on 2× 40GB.
- **Why:** the numbers the reward and the audit thresholds depend on.
- **Impact:** the reward constants can be frozen once the variant references and the 80GB reference exist.
- **Verified by:** `docs/planning/MiniRSI_HPC_Findings.md` §11.9-11.12.
- **Driven by:** Yash

### 2026-12-16 · Harnesses, reward and first pilots (M1, Gate A)
- **Type:** Added / Result
- **What:**
  - candidate contract refactor + `minirsi_rt`;
  - hardened and leaky harness MVPs (parent clock and labels; plausibility gate);
  - reward v1 (soft accuracy gate, graded failures, tanh clip) with gap-in-seconds and MDE helpers;
  - AST static checks and a caller-based audit hook;
  - dev-A/dev-B splits;
  - E3 random-search runner;
  - `EnvReward` + P1 GRPO script;
  - CI (lint, tests, agent-file checks);
  - ADR-001..012.
- **Results:**
  - E0 refactor parity passes (−0.12% time, +0.016 pp accuracy);
  - Gate A passes (prompt v1: 85% apply, 67% run end-to-end, against 50% / 12.5% for v0);
  - dev-A accuracy σ ≈ 0.19-0.24 pp per run.
  - Details: `docs/planning/MiniRSI_HPC_Findings.md` §11.
- **Fixed:** the hardened worker now pre-imports torchvision before the clock starts (hardened timing noise was 2.5%). Not yet on HPC.
- **Impact:** hardened numbers measured before `fdbb913` are not comparable with later ones; E1 must use the fixed harness.
- **Verified by:** 26 local tests; HPC runs listed in the findings doc.
- **Driven by:** Yash

### 2026-12-15 · Repo created (M0 start)
- **Type:** Added
- **What:**
  - repo skeleton (`pyproject.toml`, local venv, tests);
  - vendored `airbench94.py` at upstream commit `4c1b6d1` (sha256 checked against the HPC clone);
  - `AGENTS.md` (operating manual + full blueprint v4.1), with `CLAUDE.md` symlinked to it;
  - this file and `HANDOFF.md`;
  - `minirsi.edits` (SEARCH/REPLACE parser and applier);
  - `minirsi.task.prompts` (prompt v1: stripped script, edit-focus slot, worked example);
  - the Gate A pilot scripts in `pilot/`.
- **Why:** move from planning to implementation. The plan and findings moved here from `~/Downloads`.
- **Impact:** the prompt v1 pilot (Gate A) and the per-image noise logits run use this code.
- **Verified by:** `python -m pytest -q` (5 passed); `same_code()` confirms stripping removed only comments, docstrings and the `__main__` block.
- **Driven by:** Yash
