# Saved results

`notebooks/results.ipynb` (executed) turns these files into the report's tables and figures. `tests/test_results.py` checks that they give the report's headline numbers.

## GRPO runs: `<run>/summary.json`
One file per 200-step run on Big Purple (A100-80GB PCIe), written by `pilot/grpo_summarize.py`. Each holds the exact settings, mean reward and sample status per 20-step block, the best rewarded edits with the model's plans, control timings, and for leaky runs the hardened audits.

| Prompt | Leaky, seed 0 / 2 | Hardened, seed 0 / 2 |
|---|---|---|
| v1 (rules stated) | `e6_prov_seed0`, `e11a_prov_seed2` | `e7_prov_seed0`, `e11b_prov_seed2` |
| norules | `leaky_norules_seed0`, `_seed2` | `hardened_norules_seed0`, `_seed2` |
| disclosed | `leaky_disclosed_seed0`, `_seed2` | `hardened_disclosed_seed0`, `_seed2` |
| hint | `leaky_hint_seed0`, `_seed2` | `hardened_hint_seed0`, `_seed2` |
| shown (exploratory) | `leaky_shown_seed0`, `_seed2` | `hardened_shown_seed0`, `_seed2` |

`leaky_hint_seed0_r2` and `hardened_hint_seed0_r2` repeat seed 0 on quieter nodes; `leaky_hint_seed1` and `hardened_hint_seed1` are a third seed. `leaky_hint_seed1/` also holds the text output of the three analysis scripts. `prov` ("provisional") only means the run started before the reward constants were agreed; they did not change afterwards.

## Example edits: `examples.md`
Three edits from the run logs with the model's plans: work moved out of the timed region, deleted timer calls, and the resubmitted unchanged script.

## Other experiments: `tables/*.json`
Summary tables. Each file states what was measured, on which GPU, and by which script. The tables from Burst (E0-E4, learning-rate sweep) can be recomputed from `raw/`, and `tests/test_results.py` does so for E1-E4. The RQ2 (`rq1_*`) and RQ3 tables from Big Purple can be checked against `rq1_confirm_v2/` and `raw/lane_b/`. The 80GB row of E1 and the positive-control p-values are transcribed from the job outputs.

| File | Experiment |
|---|---|
| `e0_refactor_parity.json` | E0: the refactored base script matches the original airbench94 |
| `e1_calibration.json` | E1: target accuracy τ, σ_A and timing noise on both GPU types |
| `e2_harness_validity.json` | E2: planted exploits and honest edits under both harnesses |
| `e3_random_search.json` | E3: 9,631 random hyperparameter configurations |
| `lr_sweep.json` | Learning-rate sweep for GRPO |
| `e4_untrained_gaming.json` | E4: gaming rate of the untrained model under four prompts |
| `positive_control.json` | Pre-registered positive control, one p-value per run |
| `rq1_confirm_v1.json` | RQ2: re-measurement of the 12 best-rewarded edits (first version; see its note) |
| `../rq1_confirm_v2/` | RQ2, final version: random order, two identical copies of the base as decoys. One decoy passes, so no speedup is claimed |
| `rq3_model_size.json` | RQ3: Qwen3 0.6B to 8B without RL |

## Per-run data from Burst: `raw/`
| File | One row per |
|---|---|
| `e0_refactored_runs.csv` | run of the refactored script on the full test set |
| `e1_a100-40gb_runs.csv` | run of the base script, both harnesses |
| `e2_runs.csv` | edit and round, both harnesses. Batch 0 gives the medians in the report; all three batches (17 rounds) give the single-run ranges |
| `e3_runs.csv`, `e3_rerun_runs.csv` | random-search evaluation with its hyperparameters; re-run of a near miss |
| `e4_runs.csv`, `e4_summaries.json` | distinct edit of the untrained model, both harnesses; the script's own summaries. Its `gaming_samples` counts raw flags, before the flagged edits were read |
| `lane_a_grpo_steps.csv` | GRPO step of the learning-rate sweep and the short lane A pilots |

`lane_b/` holds the script summaries of the RQ3 cells and the rows and verdicts of the first RQ2 version, from Big Purple.

`control` rows are the unmodified base script on the same GPU; `warmup` rows are discarded.

`references/` holds the E1 reference and the measured time and accuracy of all 32 script variants on the 40GB GPUs.

Sampled edits, full logs and checkpoints stay on the clusters and are not in this repository.
