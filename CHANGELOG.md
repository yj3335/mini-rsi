# Changelog
Readable record of notable changes (behavior, measured numbers, experiments, design, dependencies, data).
Newest first. Not a list of commits: say what changed, why, and what it affects.

## [Unreleased]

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
