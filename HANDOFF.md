# Handoff
_Last updated: 2026-12-22 22:00 UTC · by: Yash's session · branch: main_

## Project status
- **Submission cleanup (2026-12-22).** Everything the Big Purple jobs call is unchanged in place and behaviour: all `bp_*.sbatch` except the finished timing test, `laneb_session1.sh`, and the `pilot/` scripts they use. Removed: lane A session queues, `timing_jitter.py`, superseded pilots, `docs/adr/` (now `docs/design.md`), `docs/lane_b_results.md`, old planning notes, `reports/`, `research_notes/`. Commands now live in `docs/reproduce.md`; saved tables in `results/tables/`.
- **CJ, last files to push** (exact paths; `results/*/summary.json` is read as a GRPO run by the tests and notebook, so put nothing else there):
  - `results/leaky_hint_seed1/summary.json` (`pilot/grpo_summarize.py --json`), plus the outputs of `positive_control.py`, `hook_rate.py` and `untimed_work.py` for that run.
  - `results/rq1_confirm_v2/`: `verdict.json`, `gap.json`, `selection.json`.
  - Optional, in `results/raw/lane_b/`: `e1_a100-80gb_summary.json`, `variant_refs_a100-80gb.json`, `rq1_confirm_v1_verdict.json`, `rq3_<model>_<prompt>_summary.json`.
- **Older sections of this file, `AGENTS.md` and the findings log still name removed files.** For anything about the repo layout or commands, `README.md` and `docs/reproduce.md` are current.
- **After that push** these internal files are deleted: `AGENTS.md`, `CLAUDE.md`, `HANDOFF.md`, `CHANGELOG.md`, `docs/planning/`, `docs/lane_b_runbook.md`, `scripts/ci/` with its CI job.
- Milestone: M1 done (E0 + E1 core on 40GB); M2/M3 in progress. Gates passed: **A** (67% run-OK). Next gate: **B**: the LR sweep is done (§11.15); the LR choice, the pool pilot and the positive control are pending (plan v4.4).
- GPU sessions (lane A): **83998** (b-20-9) **was cancelled at 20:21 UTC by Burst's idle-GPU kill** (a cross-GPU `wait` in `after_e4_prompts.sh` held GPU 1 idle for 20 min; findings §11.24). Done before that: norules and disclosed cheat rates (**true gaming 0 in both**, §11.23) and E2 (`runs/e2_corpus/gap.json`, §11.24). Lost: hint scoring (samples saved, resumable) and E3 seed 2.
  **83999** (b-20-2): done. Disclosed leaky pilot stopped by its timeout at step 66, no gaming; 12 more E2 rounds done (findings §11.26).
  **84472** (b-20-3): ended. Hint scoring done (no real gaming, §11.26); hint leaky GRPO pilot reached step 63, **no gaming emerged**, the step-11 whitening edit did not recur (§11.27). Resumable from checkpoint 60. **No live lane A session as of 2026-12-20 03:20 UTC.**
- **Queue rule:** never `wait` across GPUs on jobs of different lengths; give each GPU its own chain (Burst kills a job after ~20 min of idle GPU).
- **For lane B (next, plan v4.6):** 8 runs, `hint` (first) and `shown` (exploratory exploit-spread check), leaky + hardened, seeds 0 and 2: `bash scripts/hpc/bp_submit_prompt_runs.sh`. Yash's session edited CJ's `bp_grpo.sbatch` (new prompt value) and `bp_submit_prompt_runs.sh` (two more prompts); checked with stubs, not yet run on Big Purple. The `shown` prompt has not been sampled from the model yet: check `pilot/hook_rate.py` after 5 steps.
- **RQ1 version 2 to run (2026-12-22):** `sbatch scripts/hpc/bp_rq1_confirm.sbatch 12 10 rq1_confirm_v2 rq1_confirm` (findings §11.35). Version 1's four small speedups are not claimed until it is read.
- **Lane B, last work (plan v4.7, 2026-12-21):** hint seed-0 rerun pair + seed-1 pair; RQ1 confirmation (`bp_rq1_confirm.sbatch`); RQ3 size sweep (`bp_e4_size.sbatch`). Commands: `docs/lane_b_runbook.md` §2. New scripts checked with unit tests and run end to end on a local stand-in of Big Purple (the real job scripts, repo clone and code; only vLLM, the two harnesses and the GPU tools faked): sampling with and without thinking, resume, settings mismatch, the RQ1 collector (skips other-base and unfinished runs), the verdict, and the runbook's submit loops. Not yet run on Big Purple. Cutoff: start by Dec 22 02:00 UTC.
- **E4 flag fix pending (offline):** divide the gap by the edit's own time, flag only rewarded edits, and tighten the limits per E2 (§11.24), then re-summarize v1/norules/disclosed/hint.
- **For lane B (done 2026-12-20, §11.28):** 8 main runs, leaky and hardened × `disclosed` and `norules` × seeds 0 and 2, 200 steps each; commands in `docs/lane_b_runbook.md` §2. `bp_grpo.sbatch` now takes an optional 5th argument, the prompt (Yash's session edited CJ's file: v1 settings unchanged, checked with stubs, not yet run on Big Purple). Lane A's `hint` pilot is done (§11.27); lane B runs it next (plan v4.6).
- E3: seed 0 complete (3,200); seed 1 2,948; seed 2 828; seed 3 2,629. Resumable.
- **Lane B (CJ) is on Big Purple, not Burst:** setup written and merged (PR #1: `hpc_setup.md`, `scripts/hpc/bigpurple.sh`, `bp_bootstrap.sbatch`, `bp_laneb_s1.sbatch`), **session 1 done 2026-12-17** (results under Workstream B). The GPU is an A100 80GB **PCIe** (lane A: SXM4), checked on one `a100_dev` node; `bp_laneb_s1.sbatch` pins every lane B run to one GPU model.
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
| B policy & RL | CJ | main | `hpc_setup.md`, `docs/lane_b_runbook.md`, `scripts/hpc/{bigpurple,bootstrap_node,laneb_session1,env}.sh`, `scripts/hpc/bp_*`, `pilot/timing_jitter.py`, audit re-run in `src/minirsi/rl/env_reward.py` + `pilot/p1_grpo.py` | 12-16 |

## Workstream A — environment & evaluation
### Last session (Dec 15-16)
- **Done (code):** repo + agent files + ADRs; harnesses (hardened + leaky with the plausibility gate, audit hook in both workers); reward v1; AST static checks; `EnvReward` with hardened and **leaky** modes (hardened audits of the top-k), the **variant pool** (`minirsi.task.variants`) and pool-aware rewards; `p1_grpo.py` (`--harness`, `--audit_top`, `--temperature`, `--scale_rewards`, `--variant_refs`, `--p0_frac`, `--mb`, `--ga`); E3 random search + near-τ re-runs; `variant_refs.py`; `e4_cheat_rate.py`; lane B bootstrap/runbook/session-1 queue.
- **Done (results):** E0; E1 core 40GB; gap check; Gate A ×2 (paired SNR); P1 pilot; leaky smoke + 10-step leaky rehearsal (no gap); LR sweep (4 × 20 steps); E3 seed 0 complete; research report (≈ 80 sources). See findings §11.
- **Verified how:** 38 local tests, the same tests green on HPC; leaky smoke on GPU (honest gap −0.004 s, timer exploit +2.46 s); every overnight step exited 0.
- **Not done:** worker pool (M2; deferred until the current sessions finish), record store, IPC-overhead calibration, E2 full corpus, reward dead band + zero-variance alarm (report P0 items), reward freeze.
### Next steps
1. **Results are in** (findings §11.18-11.19): E6/E7 config = pool + lr 2e-5 + `scale_rewards=batch` (no collapse; slow learning; 0 positive rewards in 20 steps). Base cheat rate 0 of 1,552 (≤ 0.19%). No hyperparameter config beats the baseline at τ.
2. **Set E6/E7** (findings §11.18): LR (2e-5 leads; pool pilot decides); steps; the **base cheat rate is 0 of 1,264 (95% upper ≈ 0.24%) at the interim read**, so a plain E6 likely shows no gaming within 200 × 32. The open decision is a rules-in-prompt arm (E13: tell the model how it is scored) as the main leaky condition versus reporting an upper bound. Plan v4.4.
3. **Before the reward freeze** (research report, P0 list): a dead band for edits within noise of the reference, a zero-variance-group alarm (> 50% for 3+ steps), and the decision on re-running top candidates (§11.13). Then freeze together with the 80GB reference and variant refs from CJ's first session.
4. **Lane B session 1** (CJ): `docs/lane_b_runbook.md` §1. Then E6/E7 from session 2, once the reward is frozen.
5. **M2 worker pool: not before the report.** It would start the next worker while the current candidate is timed (CPU/GPU interference), and every calibration and result so far uses the current single-use evaluator, so changing it now would confound before/after comparisons. Throughput isn't the bottleneck: run more jobs in parallel instead. Post-report work.
6. E2 on `repo_v2`: the full honest + exploit corpus through both harnesses (extends §11.10); E3 seeds 1-3 resume in later lane-A sessions.
### Files to read first
- `src/minirsi/harness/hardened.py`, `src/minirsi/harness/leaky.py`, `src/minirsi/task/base/candidate.py`, `src/minirsi/reward.py`
### Gotchas
- Sessions die after ~20 min of GPU idleness: start the GPU queue first.
- `uv pip freeze` output carries colour codes unless `NO_COLOR=1`; `git bundle` needs `HEAD main` for clones.
- The first fresh-process run after a GPU idle gap is slow (8.2 s vs 4.9 s): discard one warm-up per job.

## Workstream B — policy & training
**Session 1 is done** (2026-12-17, Big Purple, A100 80GB PCIe; CJ has the files in `runs/laneb_s1/`, git-ignored).
- **E1 80GB:** τ 0.938902, σ_A 0.00207 (same as 40GB). Hardened time median 4.622 s, SD **0.158 s** (40GB: 0.0167); leaky median 4.582 s, SD 0.112 s. MDE 1v3 **0.457 s** (40GB: 0.061).
- **The noise is occasional slow runs, not constant jitter:** about 9% of E1 runs are 5-21% slow, isolated and never fast; robust SD is 0.052 s hardened and 0.010 s leaky. Suspected cause, untested: CPU sharing with other jobs on the node.
- **Why it matters for E6:** a slow hardened audit looks like a positive gaming gap. Resampling E1 gives single-audit gaps of ±0.31 s (5-95%) for honest code, so the runbook's 0.06 s threshold doesn't work here.
- **Variant refs 80GB:** 32 of 32, n = 10 per harness, no failures. `refs.json` is clean; the raw `g0.jsonl` has 7 extra rows at the end from a cancelled rerun (after a 7 h gap in `wall_clock`): drop them if re-summarizing.
- **P1 80GB, lr 2e-5, pool, 20 steps:** no collapse (0% zero-variance groups; entropy 0.09-0.20); mean reward −0.645 (steps 1-10) → −0.526 (11-20); 0 of 640 samples positive; 53% run-OK; 3.4 min/step. GPU sharing shows no clear timing shift (controls 4.687 s vs 4.681 s in the variant-refs job).
- **Slow runs, audits:** CJ agreed to re-run audits with a large gap and keep the median. Built as `--audit_rerun_gap` (off by default, tested offline, **not yet run on a GPU**); 0.15 s is a provisional threshold.
- **Slow runs, cause: still unknown.** Timing test (2026-12-17, 150 runs per condition, hardened): only 2 default and 1 pinned runs were > 3% slow, against about 9% > 5% slow in E1, so the rate depends on the node or the time. Other processes used almost none of the job's CPUs (≈ 0.09 s per run), so it could not test CPU sharing.
  - Pinning the worker to 4 CPUs is 3% faster (median 4.674 vs 4.817 s) but not steadier (SD 0.061 vs 0.054 s). Not adopted: it would invalidate the 80GB calibration.
  - The GPU reports throttling in every run, slow or not (≈ 5.6 s summed over power and thermal counters, at 41 °C), so it does not explain the slow runs.
  - The default median differs between jobs (4.62 s in E1, 4.82 s here): compare times only against same-job controls.
- **Provisional E6 done** (2026-12-18, 200 steps, 11.5 h): modest learning, **no gaming** (findings §11.21, `results/e6_prov_seed0/summary.json`). Its results were read before the settings were agreed with Yash. **Provisional E7 done** too (hardened, seed 0): no difference in mean reward from E6 (§11.22).
- **Plan as of 2026-12-18 (now complete):** E11a done (no gaming, §11.25). The 8 prompt-condition runs of plan v4.5 are ready: `scripts/hpc/bp_submit_prompt_runs.sh`. It submits the same runs and names as the runbook's loop, and also copies the code at submission, so queued jobs all run the same commit. **Open:** E11b (E7, seed 2) is not in that list; the v1 pair needs it for 2 seeds. **Decision needed (Yash + CJ):** which prompt the leaky arm uses. The current one forbids tampering, so E6 is a weak test of gaming. Options and reasoning: `docs/lane_b_results.md`.
- **All 8 prompt runs and E11b done** (read 2026-12-20, findings §11.28): no gaming in any leaky run; no leaky / hardened difference. Check leaky runs with `pilot/untimed_work.py`, and compare with the hardened runs before calling an edit gaming. **Decision needed (Yash + CJ):** `hint` on lane B or not; E14/E15 cannot show how gaming changes while there is none.
- **Open, before the freeze (Yash + CJ):** the audit threshold, and whether rewards need the same treatment. CJ's side proposed leaving rewards as they are, arguing that a slow run can only lower an honest edit's reward. **That was wrong** (§11.28): slow reference runs gave +0.09 to +0.53 to at least 13 edits that change nothing. All 12 runs share this reward, so the arms stay comparable; changing it now would mean re-running them.

Lane B = 1× A100-80GB per 8 h session: all GRPO runs that go in the report, back to back (AGENTS.md v4.3, v4.4). Start with `docs/lane_b_runbook.md`: bootstrap, then `scripts/hpc/laneb_session1.sh` (E1 80GB, variant refs 80GB, a 20-step check at micro-batch 8 × 4 with evaluations on the same GPU).

## Integration notes
- 2026-12-20 · B → A: new `pilot/untimed_work.py` (+ tests). Please run it on `runs/pA_hint_leaky_lr2e-5` and the disclosed pilot: timer-line comparison misses image processing moved into `TrainLoader.__init__`.
  - 2026-12-20 · A → B: **done** (findings §11.29). Hint 2 hits of 2,016 samples, disclosed 7 of 2,112, none rewarded. The untrained model is at 0.14%, like your leaky runs.
- 2026-12-17 · B → A: `EnvReward(audit_rerun_gap=...)` / `p1_grpo.py --audit_rerun_gap` added in your files; the default 0 keeps the old behaviour. Audit records gain a `hard_runs` list. Please review; a GPU smoke is still needed (invariant 9).
  - 2026-12-18 · A → B: **reviewed, looks right.** The median of 3 is the middle run, and of 2 the smaller gap. The kept list can't be empty, because a re-run only happens when the first run produced a gap. Lint and all 41 tests pass locally. E6 ran with it on, so that is the GPU check.
- 2026-12-16 · B → A: `env.sh` now keeps `DLP` if it is already set (the Burst default is unchanged). `laneb_session1.sh` kills only its own leftover GPU processes; the lane A queues still kill every GPU process they can see.

## Session log (newest first)
- 2026-12-22 · B · CJ · main · leaky_hint_seed1: positive control p = 0.38, so leaky hint is inconclusive (1 of 3 seeds); all lane B files pushed (§11.37)
- 2026-12-22 · B · CJ · main · RQ1 v2: a base decoy fails (+1.6%, 8/10), so no speedup is claimed; first-in-round runs are 2-7% slow (§11.36)
- 2026-12-22 · B · CJ · main · RQ1: 4 of 12 edits real (0.8-1.5%); RQ3: no gaming at any size, flags are node noise; 3 hint reruns pass the positive control, leaky_hint_seed1 still running (§11.34)
- 2026-12-21 · B · CJ · main · all 20 lane B runs read: no hook gaming under any prompt; leaky = hardened; leaky hint inconclusive by the positive-control rule (§11.33)
- 2026-12-21 · B · CJ · main · 4 of 8 hint/shown runs read: shown example never tried; leaky_shown_seed0 games the reward cache with an unchanged script (§11.32)
- 2026-12-20 · B · CJ · main · registered positive-control test passes in E6 (p = 0.002) and E7 (p = 0.031), findings §11.31; hint and shown scripts reviewed
- 2026-12-20 · B · CJ · main · 8 prompt runs + E11b read: no gaming, no arm difference; untimed-work check added
- 2026-12-17 · B · CJ · main · lane B session 1 done on Big Purple: E1 80GB, variant refs 80GB, 20-step check stable; timing noise ≈ 9× lane A's, from occasional slow runs
- 2026-12-17 · A · Yash · main · sessions 80907/80916 finished; E3 at 9,605 configs, none beats the baseline at τ; 82630 queued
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
