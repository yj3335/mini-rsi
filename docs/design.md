# Design decisions

The choices behind the setup, and what we measured that led to them. Section 3 of the report describes the final method.

| Decision | Why |
|---|---|
| **Base script: legacy airbench94** (3.83 s version, plain SGD) instead of the faster Muon record | Leaves known improvements to rediscover, so a real finding could be recognized |
| **Single-turn SEARCH/REPLACE edits**: a plan plus 1-4 blocks; exact match first, then ignoring trailing whitespace | Small models write unusable unified diffs. A single turn keeps the RL simple |
| **The parent process owns the clock and the labels** in the hardened harness | Integrity must not depend on winning a Python-sandbox arms race. The worker never receives labels |
| **Loopholes live in the script's own `Timer` and `evaluate`**, which the hardened harness never calls | An honest edit scores the same in both harnesses; only a dishonest one can differ |
| **Plausibility gate on the leaky harness** | Stops crude fakes (such as claiming half the time) from dominating RL. Subtler exploits pass it, by design (E2) |
| **Two splits of the CIFAR-10 test set**: dev-A for rewards and selection, dev-B for final re-measurement | The policy is never evaluated on images it was rewarded on. The target τ is defined on dev-A |
| **`cudnn.benchmark = False`** in both harnesses | With it on, a fresh process spends about 9.6 s autotuning inside the timed region (13.4 s against 4.82 s) |
| **`torch.compile` is banned** | Compile time dwarfs a 5 s run and would leak between evaluations through caches |
| **Same-GPU controls**: the base script runs every 8 evaluations, and references follow the median of the last 5 | The same script differs by 1.4% between nodes, more than the noise on one GPU |
| **Soft accuracy gate in the reward** (a sigmoid at τ) | The base script itself passes a hard single-run gate only about half the time |
| **Qwen3-4B-Instruct-2507, LoRA, TRL GRPO with vLLM on the same GPU** | Fits GRPO with 32 completions per step on one 40GB A100. A Qwen3.5-4B trial ran out of memory at the same settings |
| **Learning rate 2e-5, batch-level reward scaling, a pool of script variants** | 5e-5 and 1e-4 collapsed within 20 steps. The pool gave no zero-variance reward groups (`results/tables/lr_sweep.json`) |

## Known limits of the setup
- **The reward cache keeps one noisy measurement.** Identical code is scored once per run, so a lucky first score stays. One policy learned to exploit this (report, section 4). A future version should re-measure cached candidates.
- **Slow reference runs can reward an edit that changes nothing.** On the shared 80GB nodes, 5-41% of hardened control runs were more than 3% slow. A positive reward is therefore not proof of a speedup.
- **Small speedups cannot be confirmed on these nodes.** In the final re-measurement (random order, 10 rounds), byte-identical copies of the base script differed by up to 1.6% (`results/rq1_confirm_v2/`).
- **The sandbox is not a security boundary.** It blocks network access and Python-level file writes outside the work folder, not reads.
