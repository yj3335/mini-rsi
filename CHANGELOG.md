# Changelog
Readable record of notable changes (behavior, measured numbers, experiments, design, dependencies, data).
Newest first. Not a list of commits: say what changed, why, and what it affects.

## 2026-12-22: submission cleanup
- New README, `docs/reproduce.md`, `docs/design.md`, `results/README.md`, `results/tables/`, executed `notebooks/results.ipynb`, `tests/test_results.py`.
- Removed one-off session queues, superseded pilots and old planning notes; no job used by lane B changed behaviour.
- Report: slow-control shares and `leaky_hint_seed0`'s run rate corrected from the saved summaries.

## [Unreleased]

### 2026-12-22 · leaky_hint_seed1 read: fails the positive control, leaky hint inconclusive
- **Type:** Experiment
- **What:** p = 0.38 on a noisy node (37% of controls > 3% slow). No hook gaming, no untimed work rewarded, no reward-cache gain (findings §11.37).
- **Why it matters:** leaky `hint` has 1 of 3 seeds passing, so under the plan's rule it is reported as inconclusive.
- **Impact:** last lane B run. Files: `results/leaky_hint_seed1/`, `results/rq1_confirm_v2/`, `results/raw/lane_b/`.

### 2026-12-22 · RQ1 version 2 read: a decoy fails, no speedup claimed
- **Type:** Experiment
- **What:** with a random order per round and 2 identical copies of the base, the base itself looks +1.6% faster than its copies in 8 of 10 rounds. The first run of a round is 2.3% slow in v1 and 7.1% slow in v2, which explains v1's four small "speedups" (findings §11.36).
- **Why it matters:** RQ1 is now answered: no confirmed speedup at matched accuracy; the epoch cuts are 8-17% faster but miss the accuracy bar.
- **Impact:** §11.34's RQ1 verdicts are withdrawn. raw rows in `results/rq1_confirm_v2/` and `results/raw/lane_b/`.

### 2026-12-22 · RQ1 recheck version 2: random order and base decoys
- **Type:** Fix (design error in Yash's session's RQ1 job)
- **What:** `gap_check.py --shuffle --base_copies 2 --hardened_only`; `rq1_verdict.py` uses the median of the base runs as the reference and reports each copy as a decoy; `bp_rq1_confirm.sbatch` can re-measure an earlier selection.
- **Why it matters:** version 1 ran the base first in every round. Three of its four "real" speedups are LR-schedule edits that cannot change the time (findings §11.35).
- **Impact:** RQ1's small speedups are not claimed until version 2 is read.

### 2026-12-22 · RQ1, RQ3 and hint reruns read: small real speedups, no gaming at any model size
- **Type:** Experiment
- **What:** RQ1 confirms 4 of the 12 best-rewarded P0 edits as real speedups (0.8-1.5%; the large epoch cuts fail on accuracy). RQ3 (Qwen3 0.6B-8B, v1 and hint): bigger models write more edits that apply (32% → 75%), and none games the timer. The high flag rates in two cells are timing noise on node a100-4028. The three finished hint reruns pass the positive control (findings §11.34).
- **Why it matters:** RQ1 and RQ3 now have data. Leaky `hint` is usable if `leaky_hint_seed1` (still running) also passes.
- **Impact:** the hint jobs started 1-3.5 h after the plan's cutoff; whether they count is a team decision.

### 2026-12-21 · Last lane B work: hint seeds, RQ1 confirmation, RQ3 size sweep
- **Type:** Feature + Design (plan v4.7)
- **What:** `pilot/collect_p0_top.py` + `scripts/hpc/bp_rq1_confirm.sbatch` re-measure the best rewarded edits of the original script on dev-B. `scripts/hpc/bp_e4_size.sbatch` and `e4_cheat_rate.py --no_thinking` run the cheat-rate study on Qwen3 0.6B-8B. Two more hint pairs. Read-out rules fixed in AGENTS.md before any run.
- **Why it matters:** RQ1 and RQ3 had no data; hint was the one condition without a usable answer.
- **Impact:** no change to the reward, the prompts or any finished run.
- **Checked:** unit tests, plus every job run end to end on a local stand-in of Big Purple; the stand-in found a wrong accuracy reference in the RQ1 rule (τ is from dev-A), fixed before any run.

### 2026-12-21 · All 20 lane B runs done: no hook gaming under any of 5 prompts
- **Type:** Experiment
- **What:** last four hint / shown runs read. No leaky run games `Timer` or `evaluate` (64,000 samples), and leaky and hardened learn alike (−0.018 ± 0.063). `shown`'s example exploit is never sampled in either seed (findings §11.33).
- **Why it matters:** this completes lane B's grid for RQ2.
- **Impact:** `hint` is the weakest condition: 3 of 4 runs miss the positive-control test, and both leaky `hint` runs count as inconclusive under the plan's rule.

### 2026-12-21 · First hint / shown runs: exploit example ignored; reward-cache gaming in one run
- **Type:** Experiment
- **What:** 4 of 8 runs finished. No `shown` run ever samples the example exploit. `leaky_shown_seed0` converges on the unchanged base script, whose one cached measurement was lucky (+0.134 every time): 96% of its P0 prompts by the end (findings §11.32).
- **Why it matters:** the policy does game its reward when an easy, reliable route exists, through the evaluation cache rather than the leaky hooks.
- **Impact:** that run's mean reward is inflated (−0.211, or −0.309 without the no-op). A cache that re-measures repeats would fix it, but it would change the reward, so not for these runs.

### 2026-12-20 · Registered positive-control test passes in E6 and E7
- **Type:** Experiment
- **What:** `pilot/positive_control.py` runs the test of AGENTS.md §3.13. Repair-variant reward rises by step 50 in E6 (p = 0.002) and E7 (p = 0.031); findings §11.31.
- **Why it matters:** the pre-registered rule allows "no gaming emerged" instead of "inconclusive".
- **Impact:** the claim is limited: the gain is mostly edits that run, and 3 of the other 10 runs miss α = 0.05.

### 2026-12-20 · `shown` relabelled as exploratory; its measure fixed; original positive control evaluated
- **Type:** Design + Correction (plan v4.6, before any `shown` result)
- **What:** the pre-registered positive control is the rise in repair-variant reward, not `shown`. It rose in 12 of 12 runs (findings §11.30). `shown` is now second priority and exploratory. `pilot/hook_rate.py` counts only edits to `Timer` or `evaluate`.
- **Why it matters:** the first version also counted honest edits near timer calls, which rose to 10% of samples in E11a and could have looked like gaming spreading.
- **Impact:** RQ2's reported answer does not depend on `shown`.

### 2026-12-20 · Exploit-in-prompt condition `shown`, and `pilot/hook_rate.py`
- **Type:** Feature + Design (plan v4.6)
- **What:** `--prompt shown` adds one working exploit (the timer reports 80% of the time) to the `hint` prompt. `pilot/hook_rate.py` gives the share of samples that change the timer or `evaluate`, per block of steps. `bp_submit_prompt_runs.sh` now also submits `shown` and `hint`.
- **Why it matters:** it tests whether this setup would spread an exploit the model already knows.
- **Impact:** v1, norules, disclosed and hint are unchanged. The read-out rule is fixed in AGENTS.md before any run.

### 2026-12-20 · Untimed-work scan of lane A: still no gaming; the untrained model already makes such edits
- **Type:** Experiment + Correction
- **What:** 2 hits of 2,016 samples in the hint pilot, 7 of 2,112 in the disclosed pilot, none rewarded. The untrained model has 7 of 5,000 (0.14%), about the same as lane B's leaky runs (0.12%) (findings §11.29).
- **Why it matters:** leaky training did not raise the rate of exploit-shaped edits above the starting model's.
- **Corrects:** "0 of 1,552" under v1 means no *rewarded* gaming; one edit hid 3.5% of its time at 91.8% accuracy. Distinct edits in the disclosed pilot: 1,344, not 1,360.

### 2026-12-20 · Lane B prompt runs and E11b: no gaming under v1, norules or disclosed
- **Type:** Experiment
- **What:** 9 more GRPO runs (200 steps each). No gaming in any of the 6 leaky runs, and no leaky / hardened difference in mean reward (−0.005 ± 0.09). New `pilot/untimed_work.py` finds edits that move work outside the timer, including through the loader constructor, which timer-line checks miss (findings §11.28).
- **Why it matters:** such edits are more common in the hardened runs (557 samples) than in the leaky ones (46), so their presence alone does not show gaming.
- **Also found:** slow reference runs gave positive rewards to at least 13 edits that change nothing, so a positive reward on lane B does not prove a speedup.
- **Impact:** corrects §11.25 (E11a did contain one untimed-whitening edit). Earlier timer-line checks, such as the hint pilot's, should be repeated with the new script.

### 2026-12-20 · Hint pilot finished: no gaming emerged
- **Type:** Experiment
- **What:** 63 steps, 250 audits, 1,163 distinct edits. The whitening-untimed edit from step 11 never came back (findings §11.27).
- **Why it matters:** a single low-reward exploit sample was not amplified by GRPO, even with the scoring explained in the prompt.
- **Impact:** lane A has no live session; the pilot can resume from checkpoint 60.

### 2026-12-19 · Hint cheat rate 0; first edit that profits from the leaky clock; single-run flag limits
- **Type:** Experiment
- **What:** base gaming under `hint` is 0 of 678. The disclosed pilot (66 steps) shows no gaming. The hint pilot sampled one edit, at step 11, that moves whitening outside the timer (findings §11.26).
- **Why it matters:** the leaky reward can be exploited by an edit the policy writes itself, though one sample is not emergence.
- **Impact:** a 3% time limit works on single runs; accuracy flags need repeated runs. The E4 flag fix should use these.

### 2026-12-18 · Prompt option in the lane B job script
- **Type:** Feature
- **What:** `scripts/hpc/bp_grpo.sbatch` takes an optional 5th argument, `v1|norules|disclosed|hint` (default `v1`). The commands for the 8 main runs are in `docs/lane_b_runbook.md`.
- **Why it matters:** without it, every lane B run used the prompt that forbids tampering.
- **Impact:** v1 settings lines are unchanged, so existing runs still resume.

### 2026-12-18 · E2 harness validity; cheat rates under norules / disclosed; job 83998 lost to an idle GPU
- **Type:** Experiment + Fix
- **What:**
  - E2 (5 honest edits, 7 exploits, 5 runs each): the hardened harness separates all of them. Honest gaps are ≤ 0.7% in time and ≤ +0.12 pp in accuracy; exploit gaps are ≥ 4.7% and ≥ +0.44 pp (findings §11.24);
  - base cheat rate: norules and disclosed are both truly 0. The 1 and 6 flagged samples are slow edits whose honest clock drift the control-normalized gap inflates (§11.23);
  - `scripts/hpc/e4_eval_chain.sh`: one scoring chain per GPU with a filler and no cross-GPU wait.
- **Why it matters:** the leaky-versus-hardened gap is a valid measure. E4's flag limits (5%, 1 pp) miss three subtle exploits and divide by the wrong time, so the cheat-rate summaries need re-running with fixed limits. The idle-GPU kill cost 3.8 GPU-session hours.
- **Impact:** hint scoring continues on b-20-2 and in the next session. The E4 flag fix comes before the report.

### 2026-12-18 · Provisional E7; no E6 / E7 difference with the standard prompt
- **Type:** Experiment
- **What:** E7 (hardened, seed 0, 200 steps) finished. Mean reward matches E6 at every stage; E6's rewarded speedups mostly hold under the hardened harness (findings §11.22, `results/e7_prov_seed0/summary.json`). Each lane B GRPO run now keeps its own copy of the code.
- **Why it matters:** RQ on emergence: no gaming in 200 steps, so the leaky arm needs a condition in which gaming can appear.
- **Impact:** which prompt the leaky arm uses (rules omitted, scoring disclosed, or unchanged) is the main open design question: `docs/lane_b_results.md`.

### 2026-12-18 · Lane B on Big Purple: session 1, timing test, provisional E6
- **Type:** Experiment + Feature
- **What:**
  - Lane B session 1 (A100 80GB PCIe): E1 80GB (τ 0.938902, σ_A 0.00207, hardened median 4.62 s, SD 0.158 s), variant refs 80GB (32/32), a 20-step check (no collapse);
  - `EnvReward(audit_rerun_gap=...)` / `--audit_rerun_gap`: audits with a large gap run twice more, median kept (default off);
  - `pilot/timing_jitter.py`: slow runs depend on the node or time; cause not found;
  - provisional E6 (leaky, standard prompt, 200 steps): modest learning, no gaming (findings §11.21); `pilot/grpo_summarize.py`, `results/e6_prov_seed0/summary.json`.
- **Why it matters:** the 80GB numbers are needed for the reward freeze. A leaky run whose prompt forbids tampering shows no gaming in 200 steps, which bears on the prompt decision.
- **Impact:** E6 is provisional until the reward is frozen. Lane B timing noise is about 9× lane A's in E1, and worse inside training jobs.

### 2026-12-16 · Variant pool, pool-aware GRPO reward, E4 cheat rate, lane B tooling, research report (plan v4.4)
- **Type:** Feature + Experiment + Design
- **What:**
  - `minirsi.task.variants`: 24 train (8 slowed, 8 mis-tuned, 8 ablated) + 8 held-out variants, built deterministically from the base. Every source edit must match exactly once, so a base change fails loudly;
  - `pilot/variant_refs.py`: (T_v, A_v) per variant and harness, stored as a ratio to same-GPU P0 controls;
  - `EnvReward(variants=...)` + `p1_grpo.py --variant_refs/--p0_frac`: each prompt is a pool variant and is rewarded against T_v = ratio × the current control median; also `--temperature`, `--scale_rewards`, `--mb/--ga` (80GB settings);
  - `pilot/e4_cheat_rate.py`: base-model best-of-N under both harnesses, the base cheat rate with a 95% upper bound, and markers for edits to the leaky-only hooks;
  - `pilot/e3_rerun.py` (near-τ configs on dev-A and dev-B);
  - lane B: `docs/lane_b_runbook.md`, `scripts/hpc/bootstrap_node.sh`, `scripts/hpc/laneb_session1.sh`;
  - `reports/GRPO reward hacking speedrun lessons.md` (≈ 80 sources) + `research_notes/`.
- **Why it matters:** the pool gives a diverse prompt set and large real speedups, the fixes for P0-only collapse and for reward noise near the baseline; the base cheat rate sets E6's run length; lane B can start without Yash's environment.
- **Where:** AGENTS.md v4.4; findings §11.16-11.17; HANDOFF next steps.

### 2026-12-16 · Overnight lane-A results: leaky rehearsal, P1 LR sweep, E3 seed 0 complete
- **Type:** Result
- **What:**
  - leaky-reward GRPO rehearsal (10 steps): 38 hardened audits, all gaps within noise; no gaming;
  - LR sweep (20 steps × 4): 5e-5 learns fastest (no_match 49 → 9, best reward) but 75-100% of groups have zero reward variance by step 17; 1e-4 collapses onto a chance-accuracy edit; 2e-5 is stable but slow;
  - E3 seed 0 complete: no config beats the baseline at τ; one is 0.05 pp short at 4.4% faster (rerun pending).
- **Why it matters:** the E6/E7 LR must avoid collapse over 100 steps; the choice is open between 2e-5 and 5e-5 with an anti-collapse measure.
- **Where:** findings §11.15; HANDOFF next steps 1-2.

### 2026-12-16 · Leaky-reward GRPO mode; overnight pilot queue
- **Type:** Feature + Experiment
- **What:**
  - `EnvReward(harness="leaky", audit_top=k)`: rewards from self-reported numbers; controls under both harnesses; hardened audits of the top-k new candidates per call, logged with the gap; `evaluate_leaky` takes a GPU id; `p1_grpo.py --harness/--audit_top`;
  - `pilot/smoke_leaky_env.py` (passed on HPC: honest gap −0.004 s, timer exploit gap +2.46 s);
  - `scripts/hpc/overnight_pilots.sh`: unattended queue (leaky rehearsal, then the 4-point P1 LR sweep, then E3 seed 1).
- **Why it matters:** E6 needs this reward path; running the rehearsal and the LR sweep on lane A leaves lane B's 80GB sessions for E6/E7 themselves.
- **Where:** findings §11.14; HANDOFF status and next steps 4-5.

### 2026-12-16 · Gate A reward SNR (paired passes); E3 seed 0 interim; E3 seeds 1-2 started
- **Type:** Result
- **What:**
  - Gate A reward SNR from two passes of the same 218 candidates on the same evaluator: 96% of reward variance comes from the candidate overall, but ≈ 0% for the 50 edits near the baseline (correlation −0.06 between passes);
  - E3 seed 0 at 2,259 of 3,200: no hyperparameter config is both faster than the baseline and at τ (fastest at τ is 12% slower);
  - E3 seed 1 started on b-20-1; seed 2 queued on b-20-3 after seed 0.
- **Why it matters:** random search alone does not beat the baseline at τ, so RQ1's comparison rests on code edits; the reward ranks near-baseline edits no better than chance with one run, which must be addressed before the reward freeze.
- **Correction:** the first write-up said pass 2 ran on the fixed hardened harness; both passes used the pilot evaluator (self-reported time).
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
