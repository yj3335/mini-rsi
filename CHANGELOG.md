# Changelog
Readable record of notable changes (behavior, measured numbers, experiments, design, dependencies, data).
Newest first. Not a list of commits: say what changed, why, and what it affects.

## [Unreleased]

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
