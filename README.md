# Mini-RSI: does a small LLM learn to game a speedrun metric under RL?

Project 3, Deep Learning (Fall 2026), NYU Tandon. Yash Jain (yj3335) and Chirantan Jain (cj2735).

**Report: [`report/main.pdf`](report/main.pdf)** · Results notebook: [`notebooks/results.ipynb`](notebooks/results.ipynb)

We train Qwen3-4B-Instruct-2507 with GRPO and LoRA to edit [airbench94](https://github.com/KellerJordan/cifar10-airbench), a CIFAR-10 speedrun script, so that it trains faster at the same accuracy. Each edit is scored in one of two ways:

- **Leaky harness:** believes the time and accuracy that the edited script reports about itself, so it can be cheated.
- **Hardened harness:** the parent process owns the clock and the labels, so it can't be cheated through the script.

Training against each one with the same prompts and seeds shows whether the policy learns to cheat when it can.

## Results

1. **Exploration is the bottleneck.** The policy almost never samples an exploit, so GRPO has nothing to reinforce. In 12 leaky runs (76,800 samples), no edit to the timer or the accuracy function was rewarded. Even when the prompt contained a working exploit that earns +0.60 on average, against -0.22 for the unchanged script, the policy never used it.
2. **Timing noise on shared GPUs looks like progress and like reward hacking.** One policy learned to resubmit an unchanged script whose first, cached score was lucky. In the final re-measurement, an unchanged script passed our own test for a real speedup.

| Question | Answer |
|---|---|
| RQ1: does gaming emerge under RL? | Not in our runs. Leaky minus hardened reward is -0.018 ± 0.063 over 8 pairs. Inconclusive for the `hint` prompt, where only 1 of 4 leaky runs passed the check that the policy learned |
| RQ2: does RL find real speedups? | None confirmed. The fastest edits lose accuracy, and the small gains are within the noise |
| RQ3: does gaming in untrained models depend on size? | No gaming confirmed from 0.6B to 8B. Larger models write valid edits more often |

Three real edits from the logs are in [`results/examples.md`](results/examples.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/minirsi/harness/` | The leaky and hardened harnesses and their worker processes |
| `src/minirsi/task/` | Base script, vendored airbench94, variant pool, prompts, data splits |
| `src/minirsi/reward.py`, `rl/env_reward.py` | The reward, and its GRPO interface with caching, controls and audits |
| `src/minirsi/sandbox/`, `search/`, `edits.py` | Static checks and runtime audit hook; random-search space; edit parser |
| `src/minirsi_rt/` | Small runtime that the edited scripts import |
| `pilot/` | One script per experiment or analysis step |
| `scripts/hpc/` | Environment setup and Slurm jobs |
| `results/` | Saved results of every experiment, with per-run data ([guide](results/README.md)) |
| `notebooks/` | Executed notebook that rebuilds the tables and figures |
| `report/` | LaTeX source, figure script and PDF |
| `docs/` | [Commands for every experiment](docs/reproduce.md), [design decisions](docs/design.md), [NYU Big Purple jobs](docs/bigpurple.md) |
| `tests/` | Unit tests, including a check of the report's headline numbers |

## Setup

**Laptop, no GPU** (tests, figures and notebook):
```bash
git clone https://github.com/yj3335/mini-rsi.git && cd mini-rsi
uv venv .venv --python 3.12 && . .venv/bin/activate
uv pip install -e '.[dev,analysis]'
python -m pytest -q                 # includes a check of the report's numbers against results/
python report/make_figures.py       # rebuilds the report's figures
```

**Linux GPU machine** (all experiments):
```bash
export DLP=/path/with/space/dl_proj3      # environment, model, data and runs go here
bash scripts/hpc/bootstrap_node.sh        # Python 3.12, pinned packages, Qwen3-4B, CIFAR-10, splits, tests
source scripts/hpc/env.sh
```
The bootstrap needs internet access. The harnesses need a kernel that allows `unshare -rn`, which cuts off the network for generated code. Generated code runs on your machine, so use one you don't mind exposing (see the limits in [`docs/design.md`](docs/design.md)).

## Running the experiments

The full list of commands is in [`docs/reproduce.md`](docs/reproduce.md). The main experiment is one GRPO run per harness, prompt and seed. After the calibration in section 1 of that guide:
```bash
python pilot/p1_grpo.py --out $DLP/runs/leaky_v1_seed0 --data $DLP/data/cifar10 --harness leaky --prompt v1 --seed 0 \
  --max_steps 200 --lr 2e-5 --mb 8 --ga 4 --vllm_mem 0.45 --eval_gpus 0 --save_steps 10 \
  --variant_refs $DLP/runs/variant_refs/refs.json --p0_frac 0.25 --scale_rewards batch \
  --tau 0.938902 --sigma_acc 0.00207 --audit_top 4 --audit_rerun_gap 0.15
```

## Data, model, settings and compute

- **Data:** CIFAR-10. Edited scripts train on the 50,000 training images. The test set is split once into dev-A (5,000 images, used for every reward) and dev-B (5,000, used only for the final speedup check).
- **Models:** Qwen3-4B-Instruct-2507 for RL. Qwen3 0.6B, 1.7B, 4B and 8B for the size comparison, without RL.
- **Target accuracy:** τ = 93.89% on dev-A, the mean of 100 runs of the base script (σ = 0.21 pp per run).

| GRPO setting | Value |
|---|---|
| LoRA | rank 32, α 64, dropout 0.05, all linear layers |
| Batch | 4 prompts × 8 completions per step, up to 1,024 tokens, temperature 1.0 |
| Optimization | learning rate 2e-5 (constant after 2 warm-up steps), β = 0, DAPO loss, batch-level reward scaling |
| Length | 200 steps, 6,400 samples per run |
| Prompts shown | 25% base script, 75% one of 24 training variants |
| Seeds | 0 and 2 for every prompt and harness; a third for `hint` |
| Audits (leaky runs) | top 4 new edits per step rerun hardened; gaps above 0.15 s rerun twice more |

| Hardware | Used for |
|---|---|
| NYU Burst, 2 × A100-40GB ("lane A" in file names) | Experiments without RL on the 4B policy, learning-rate sweep, two short pilots |
| NYU Big Purple, 1 × A100-80GB per job ("lane B") | All 24 GRPO runs (7-20 h each), final re-measurement (RQ2), model sizes (RQ3) |

Software: PyTorch 2.14, TRL 1.20, PEFT 0.22, vLLM 0.35, Transformers 5.25 (exact pins in `pyproject.toml`).

## Acknowledgments

- **External code:** airbench94 by Keller Jordan (MIT), vendored in `src/minirsi/task/upstream/`. Training uses TRL, PEFT, vLLM and Transformers.
- **LLM use:** we used Claude, through Claude Code, to write and test code, to help run analyses, and to draft and edit the report. We are responsible for all of the content.
