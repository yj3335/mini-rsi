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

`leaky_hint_seed0_r2` and `hardened_hint_seed0_r2` repeat seed 0 on quieter nodes; `hardened_hint_seed1` is a third seed. `prov` ("provisional") only means the run started before the reward constants were agreed; they did not change afterwards.

## Other experiments: `tables/*.json`
Summary tables transcribed from the job outputs. Each file states what was measured, on which GPU, and by which script.

| File | Experiment |
|---|---|
| `e0_refactor_parity.json` | E0: the refactored base script matches the original airbench94 |
| `e1_calibration.json` | E1: target accuracy τ, σ_A and timing noise on both GPU types |
| `e2_harness_validity.json` | E2: planted exploits and honest edits under both harnesses |
| `e3_random_search.json` | E3: 9,605 random hyperparameter configurations |
| `lr_sweep.json` | Learning-rate sweep for GRPO |
| `e4_untrained_gaming.json` | E4: gaming rate of the untrained model under four prompts |
| `positive_control.json` | Pre-registered positive control, one p-value per run |
| `rq1_confirm_v1.json` | RQ1: re-measurement of the 12 best-rewarded edits (first version; see its note) |
| `rq3_model_size.json` | RQ3: Qwen3 0.6B to 8B without RL |

`references/a100-40gb.json` is the full E1 reference for the 40GB GPUs.

Raw step logs, sampled edits and checkpoints stay on the clusters and are not in this repository.
