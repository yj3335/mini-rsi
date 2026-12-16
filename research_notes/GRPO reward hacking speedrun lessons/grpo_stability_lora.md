# Practical GRPO training stability for small LLMs with LoRA (entropy collapse, zero-variance groups, LR, noisy rewards), as of Dec 2026

Our setup: Qwen3-4B-Instruct-2507, TRL GRPOTrainer, LoRA r=32 alpha=64 all-linear (PEFT scaling alpha/r = 2), vLLM colocate, 4 prompts x 8 gens = 32 completions per step, loss_type="dapo", beta=0, temperature 1.0, constant LR, 20-step pilots, a nearly identical prompt every step. Reward is graded in [-2, 2] from execution and is noisy near baseline.

Note on TRL versions: TRL parameter facts below come from the TRL `main` docs fetched Dec 2026. Before relying on a flag in our pinned TRL 1.20, check it exists, e.g. `python -c "from trl import GRPOConfig; print(sorted(GRPOConfig.__dataclass_fields__))"`.

## Q1. Recommended LR for LoRA RL/GRPO, and how LR interacts with rank/alpha

### Takeaway
Thinking Machines found the best LoRA LR is about 10x the full-fine-tuning LR, and about 15x for runs under about 100 steps. Their 1/r parametrization with alpha=32 makes that optimum roughly independent of rank. Full-FT GRPO LRs in the literature are about 1e-6 (DAPO) down to 5e-7 (Entropy Mechanism). That puts LoRA RL at about 1e-5 to 1.5e-5 with alpha=32. Our alpha/r is 2, double what TML's parametrization gives at r=32, so our nominal 5e-5 acts roughly like 1e-4 in their terms. That is far above the documented sweet spot and matches the collapse we saw.

### Cited Findings
**Source cards**
- **LoRA Without Regret.** John Schulman and Thinking Machines Lab, Sept 2025. https://thinkingmachines.ai/blog/lora/
  - Summary: LoRA matches full FT for policy-gradient RL, even at rank 1, given the right LR and all-layer targeting.
  - Specifics: optimal LoRA LR is about 10x the full-FT LR in both SFT and RL ("shows up in every U-shaped plot"). For short runs (roughly under 100 steps, anecdotal) the multiplier is about 15x. Scaling is alpha/r with alpha=32, and the 1/r factor makes the optimal LR roughly rank-independent. The optimum varies by less than 2x between rank 4 and 512, and rank 1 has a somewhat lower optimum. Init is the standard PEFT one (B=0, same LR for A and B). Schedule was constant LR with no warmup or cooldown. Apply LoRA to all layers, especially MLP: attention-only LoRA underperformed MLP-only in RL. LoRA tolerated large batches less well than full FT (shown in SFT, not tested in RL). RL is about O(1) bits per episode, so low capacity suffices. RL setup: GRPO-like group-mean centering with importance-sampling correction, on Llama-3.1-8B base (MATH/GSM8K) and Qwen3-8B-base (DeepMath). The blog gives exact RL LR values only in figures.
  - Takeaway for us: r=32 is more capacity than RL needs, which is harmless. LR and alpha are what matter. — [TML blog](https://thinkingmachines.ai/blog/lora/)
- **TRL guide "LoRA Without Regret".** Hugging Face TRL, 2025-2026. https://huggingface.co/docs/trl/main/en/lora_without_regret
  - Summary: TRL reproduction of the TML results.
  - Specifics: SmolLM3-3B GRPO reproduction used LoRA LR 1.0e-5 against full-FT LR 1.0e-6 (10x), with r=1, alpha=32, dropout 0, all-linear, max_completion_length 4096, and 500 steps on OpenR1-Math-220k. The LoRA reward curve matched full FT. The Jobs recipe for Qwen3-0.6B used lr 1e-6, cosine, beta 0, num_generations 16, grad-accum 8, r=1, alpha=32, vLLM colocate, max_steps 200. The Python snippet instead uses lr 5e-5, r=1, alpha=32, num_generations 8. So the guide itself contains conflicting LR examples. The guide's table recommends RL rank 1-32 ("any size") and an effective batch size under 32 because LoRA is less batch-tolerant.
  - Takeaway for us: the measured LoRA/full-FT pair is 1e-5 vs 1e-6 at alpha=32. — [TRL docs](https://huggingface.co/docs/trl/main/en/lora_without_regret)
- **Unsloth LoRA Hyperparameters Guide.** Unsloth, 2025. https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
  - Specifics: 2e-4 is a starting LR for SFT LoRA, and 5e-6 for RL (DPO/GRPO). Rank 16-32 is typical, with alpha = r or 2r and warmup of 5-10% of steps. The HF LLM-course Unsloth GRPO example uses learning_rate=5e-6.
  - Takeaway for us: Unsloth's 5e-6 is about 10x below the TML/TRL LoRA advice. It matches our observation that 5e-6 "barely moves" in 20 steps. — [Unsloth guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide); [HF LLM course ch12.6](https://huggingface.co/learn/llm-course/en/chapter12/6)
- **DAPO** (ByteDance Seed / Tsinghua AIR / HKU, 2025). Full-FT reference LR: AdamW, constant 1e-6, with 20 rollout-step linear warmup. — [DAPO HTML](https://arxiv.org/html/2503.14476v2)
- **The Entropy Mechanism of RL for Reasoning LMs** (Cui et al., 2025). Full-FT policy LR 5e-7 in their general RL setup. — [arXiv HTML](https://arxiv.org/html/2505.22617)
- **TRL GRPOConfig default** `learning_rate` = 1e-6, unlike the TrainingArguments default of 5e-5. — [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **"When Gradient Importance Lies: Adaptive LoRA Rank Allocation Fails Under GRPO"** (arXiv 2605.07366, 2026) came up in search. I did not read it, so it is noted only as a lead for the claim that rank-adaptive LoRA tricks may not transfer to GRPO. — [arXiv PDF](https://arxiv.org/pdf/2605.07366)

### Inferences
- Effective-LR mapping (my derivation, not from a source). With B initialized to zero, early updates to W are proportional to (alpha/r) x lr. TML's parametrization gives alpha/r = 32/r, which is 1 at r=32. Ours is 64/32 = 2, so our runs map to TML-equivalent LRs of about 2x the nominal value:
  - 5e-6 → ~1e-5
  - 2e-5 → ~4e-5
  - 5e-5 → ~1e-4
  - 1e-4 → ~2e-4

  Against a full-FT GRPO LR of about 1e-6 and a 10-15x multiplier, the documented sweet spot is about 1e-5 to 1.5e-5 TML-equivalent. That is nominal **5e-6 to 7.5e-6 at our alpha=64**, or 1e-5 to 1.5e-5 if we drop to alpha=32. This conflicts with our observation that nominal 5e-6 "barely moves." Two likely reasons: our batch is tiny (32 completions vs 512x16 in DAPO), and only 20 steps pass, so a 4B instruct model needs more steps at the safe LR to show movement. A reasonable compromise is nominal **1e-5 to 2e-5 at alpha=64** (the 2e-5 run stayed diverse), with a short warmup and the anti-collapse measures from Q2, rather than 5e-5.
- Halving alpha to 32 at r=32 is the same as halving the LR. Change one knob, not both, so runs stay comparable.
- The TRL guide's 5e-5 at r=1, alpha=32 means scaling 32. That is a very different effective LR from 5e-5 at r=32, alpha=64. Copying "5e-5" across configs without accounting for alpha/r is a likely trap.

### Gaps
- TML gives exact RL LR values only in figures, so the full-FT RL optimum for Llama-8B / Qwen3-8B is not stated in text.
- I found no source testing LoRA GRPO on a 4B *instruct* model with code-execution rewards, or LR vs batch-size curves for RL specifically. TML's batch-size finding is SFT-only.

## Q2. Remedies for entropy/mode collapse and zero-std groups, and which are available in TRL

### Takeaway
Our collapse pattern (entropy 0.17→0.13, then 75-100% of groups zero-std) is the classic one documented by DAPO and the Entropy Mechanism paper. The main levers available in TRL are:
- lower LR, or LR plus warmup
- `top_entropy_quantile=0.2`
- `use_adaptive_entropy` with an `entropy_target` near our starting entropy
- `scale_rewards="batch"` or `"none"`
- more `num_generations`
- prompt diversification

Clip-higher (`epsilon_high=0.28`) is available but probably **inert in our setup**: with one optimizer step per generation batch, the ratio is about 1, so clipping never fires. DAPO dynamic sampling is not documented in TRL.

### Cited Findings
**Source cards**
- **DAPO: An Open-Source LLM RL System at Scale.** Qiying Yu et al., ByteDance Seed / Tsinghua AIR / HKU, 2025. https://arxiv.org/abs/2503.14476
  - Summary: four tricks on top of GRPO reach 50 on AIME24 with Qwen2.5-32B base, in 50% of DeepSeek-R1-Zero-Qwen-32B's steps.
  - Specifics:
    - Clip-Higher: eps_low=0.2, eps_high=0.28. This lets low-probability exploration tokens rise and raises entropy. eps_low is left alone because raising it collapses the sampling space.
    - Dynamic sampling: drop prompts whose group is all-0 or all-1 and oversample until the batch is full. Total time is "not significantly affected" and convergence is faster.
    - Token-level loss: stabler, with a small gain (41→42 AIME).
    - Overlong filtering and soft punishment: L_max 16,384, L_cache 4,096.
    - Training: batch 512 prompts x 16 responses, mini-batch 512 (16 grad updates per rollout step), lr 1e-6 constant with 20-step warmup, eval at T=1.0, top-p 0.7.
    - With naive GRPO, entropy "decreases quickly" and groups became nearly identical, which is exactly our symptom. A slow upward entropy trend helped. Too high entropy gives gibberish.
  - Takeaway for us: zero-std filtering plus oversampling is the canonical fix. TRL only gives us the metric (`frac_reward_zero_std`). — [DAPO HTML](https://arxiv.org/html/2503.14476v2)
- **The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models.** Ganqu Cui et al. (Shanghai AI Lab / Tsinghua / UIUC et al.), May 2025. https://arxiv.org/abs/2505.22617
  - Summary: an empirical law R = -a·e^H + b, so performance saturates as entropy goes to 0. Entropy change is driven by the covariance between action log-prob and advantage, which is mostly positive, so entropy declines monotonically.
  - Specifics:
    - Clip-Cov: clip ratio r=2e-4, covariance bounds omega_low=1, omega_high=5.
    - KL-Cov: top-k fraction 2e-3 (7B) or 2e-4 (32B), beta=1 on those tokens only.
    - Setup: Qwen2.5-7B and 32B on DAPO-MATH, 8 rollouts per prompt, 256 prompts, T=1, 8 policy updates per rollout, zero-variance prompts filtered.
    - Gains: 7B goes from 38.6 (GRPO) to 40.4/40.6. 32B goes from 45.8 to 50.3/52.2, including +15.0 AIME24. KL-Cov keeps entropy more than 10x higher.
    - Key negative results: an entropy-loss bonus is very coefficient-sensitive. 1e-4 and 1e-3 have minor effect, 0.01 makes entropy explode, and 0.005 stabilizes entropy but does not beat the baseline. A reference-KL penalty gives stable entropy but "fails to improve the policy and degrades performance."
    - Timing: 73% of entropy consumption and 76% of the gain happen in the first 200 gradient steps.
  - Takeaway for us: entropy bonus and KL are weak tools. Covariance-targeted control works better but is not in TRL (TRL has no clip_cov/kl_cov flag in the docs). — [arXiv HTML](https://arxiv.org/html/2505.22617)
- **Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RLVR.** Shenzhi Wang, ..., Junyang Lin (Qwen team), June 2025. https://arxiv.org/abs/2506.01939
  - Summary: only about 20% of CoT tokens are high-entropy "forks", and gradients on those carry the RLVR gains.
  - Specifics: training on the top 20% entropy tokens only is comparable to full updates on Qwen3-8B. It gives +4.79 AIME25 and +5.21 AIME24 on 14B, and +11.04 AIME25 and +7.71 AIME24 on 32B. Training only on the bottom 80% hurts badly.
  - TRL: `top_entropy_quantile` (default 1.0, paper recommends 0.2).
  - Takeaway for us: cheap to try, and it focuses updates on the "which edit" fork tokens. The gain was neutral at 8B, so expect little at 4B. Its main value is lowering pressure on low-entropy boilerplate tokens. — [arXiv](https://arxiv.org/abs/2506.01939); [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO).** Zichen Liu, Changyu Chen, ..., Min Lin (Sea AI Lab / NUS), Mar 2025. https://arxiv.org/abs/2503.20783
  - Summary: GRPO's per-sequence length normalization and per-group std normalization are biased. The first inflates the length of wrong answers. The second adds a question-difficulty bias.
  - Specifics: Dr. GRPO uses a constant normalizer and no std scaling. It reaches 43.3% AIME24 with a 7B base.
  - TRL: `loss_type="dr_grpo"` and `scale_rewards=False`/`"none"` ("Dr. GRPO paper recommends not scaling rewards").
  - Takeaway for us: see the inference below on why group-std scaling amplifies our timing noise. — [arXiv](https://arxiv.org/abs/2503.20783); [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **Lite PPO / "Tricks or Traps? A Deep Dive into RL for LLM Reasoning"** (arXiv 2508.08221, 2025). Recommends group-mean with batch-level std. TRL: `scale_rewards="batch"`. — [TRL docs referencing 2508.08221](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **GSPO: Group Sequence Policy Optimization.** Chujie Zheng, ..., Junyang Lin (Qwen), July 2025. https://arxiv.org/abs/2507.18071
  - Summary: uses a sequence-likelihood importance ratio with sequence-level clipping. Claims better efficiency than GRPO and stabilizes MoE RL. Used for Qwen3.
  - TRL: `importance_sampling_level="sequence"`, plus the related `loss_type="luspo"` (2602.05261) and `"vespo"` (2602.10693).
  - Takeaway for us: GSPO fixes off-policy token-ratio noise. We are essentially on-policy with a dense 4B model, so expect little effect on our collapse. — [arXiv](https://arxiv.org/abs/2507.18071); [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)
- **ProRL: Prolonged RL Expands Reasoning Boundaries.** Mingjie Liu, Shizhe Diao, ..., Yi Dong (NVIDIA), May 2025. https://arxiv.org/abs/2505.24864
  - Summary: sustained RL on a 1.5B model (Nemotron-Research-Reasoning-Qwen-1.5B) uses KL control, periodic reference-policy reset, and a diverse task suite to keep improving. Gains correlate with training duration and base competence.
  - Takeaway for us: their stability recipe depends on task diversity. Our single near-identical prompt is the opposite regime. — [arXiv](https://arxiv.org/abs/2505.24864)
- **No Prompt Left Behind (RL-ZVP).** Thanh-Long V. Le, Myeongho Jeon, Kim Vu, Viet Lai, Eunho Yang. ICLR 2026, arXiv 2509.21880. https://arxiv.org/abs/2509.21880
  - Summary: extracts signal from zero-variance prompts by directly rewarding correctness or penalizing errors, modulated by token-level entropy, instead of discarding those prompts. Up to +8.61 accuracy and +7.77 pass rate over GRPO on six math benchmarks. It beats filtering baselines.
  - Takeaway for us: not in TRL. Conceptually, a group of 8 identical bad edits could still get a negative push instead of zero gradient. — [arXiv](https://arxiv.org/abs/2509.21880)
- **RL with One Training Example (1-shot RLVR).** Yiping Wang, ..., Yelong Shen (UW / Microsoft), Apr 2025 (v3 Oct 2025). https://arxiv.org/abs/2504.20571
  - Summary: one training example lifts Qwen2.5-Math-1.5B MATH500 from 36.0% to 73.6%, matching a 1.2k-example set. It works across Qwen-7B, Llama-3.2-3B-Instruct and R1-Distill-1.5B, with both GRPO and PPO. The authors say "promoting exploration (e.g., adding entropy loss with an appropriate coefficient)" is critical in 1-shot RLVR. Most of the effect is from the policy-gradient loss.
  - Takeaway for us: the closest published analog to our single-prompt regime. It is evidence that single-prompt RL can work but needs explicit exploration pressure. — [arXiv](https://arxiv.org/abs/2504.20571)
- **Skywork-OR1 adaptive entropy** (arXiv 2505.22312), as implemented in TRL.
  - TRL flags: `entropy_coef` (default 0), `use_adaptive_entropy` (default False), `entropy_target` (default 0.2 nats), `entropy_coef_delta` (0.005), `entropy_coef_min/max` (0/1).
  - The docs warn that the default target "almost never triggers" for normal 2-10 nat models, so set it near the early logged `entropy`. The coefficient applies only when entropy is at or below the target.
  - Takeaway for us: our logged entropy is about 0.17, so the default 0.2 *would* engage. Setting `entropy_target≈0.17` holds entropy at the starting level. — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

**TRL GRPOConfig knobs relevant to collapse** (TRL main docs, https://huggingface.co/docs/trl/main/en/grpo_trainer):

| Knob | What the docs say |
|---|---|
| `epsilon` | Default 0.2 |
| `epsilon_high` | Default equals epsilon. DAPO recommends 0.28. With `loss_type="cispo"` it is ε_max, default 5.0 per ScaleRL 2510.13786 |
| `delta` | INTELLECT-2 two-sided clip, greater than 1+ε |
| `beta` | Default 0. The reference model is not loaded at 0. R1 used 0.001 |
| `num_iterations` | Default 1. "When μ=1 the objective reduces to the original" |
| `steps_per_generation` | Defaults to gradient_accumulation_steps |
| `scale_rewards` | "group" (default) / "batch" / "none" |
| `loss_type` | grpo / dr_grpo / dapo (default) / bnpo / cispo / sapo / luspo / vespo |
| `importance_sampling_level` | "token" / "sequence" (GSPO) |
| `top_entropy_quantile` | See 80/20 card above |
| `entropy_coef`, `use_adaptive_entropy` | See Skywork-OR1 card above |
| `mask_truncated_completions` | DAPO overlong filtering |
| `temperature`, `top_p`, `top_k`, `min_p` | Sampling. `top_p` < 1 needs a vLLM sampling mask for IS correctness |
| `off_policy_mask_threshold` | DeepSeek-V3.2 off-policy sequence masking, e.g. 0.5 |
| `multi_objective_aggregation` | "normalize_then_sum" per GDPO 2601.05242 |
| `vllm_importance_sampling_correction` | Default True, mode "sequence_mask", clip_max 3.0 |

Logged metrics include `frac_reward_zero_std`, `entropy`, `clip_ratio/*`, and `sampling/*`. Dynamic sampling (DAPO-style filter and oversample) is **not documented** in TRL GRPO.

### Inferences
- **Clip-higher is likely a no-op for us.** We generate 32 completions and take one optimizer step per generation batch (num_iterations=1, steps_per_generation=grad_accum). The policy ratio is then ≈1 apart from vLLM/trainer numerical mismatch, so neither `epsilon` nor `epsilon_high` binds. Check that `clip_ratio/*` stays ≈0 in our logs. To make clip-higher matter we would need μ>1 or more steps per generation, which also adds off-policy risk. For the same reason, the Spurious-Rewards clipping-bias mechanism (Q3) mostly does not apply to us.
- **Group-std scaling is actively harmful given our noise.** When all 8 samples are the same edit, their true reward is identical and any spread is timing noise. With `scale_rewards="group"`, that tiny noise is divided by a tiny std (plus eps), producing unit-magnitude advantages that are pure noise. The model then gets full-strength random gradients exactly when it has collapsed. `scale_rewards="batch"` (Lite PPO) or `"none"` (Dr. GRPO) fixes this by keeping small spreads small. This is my reasoning from the TRL definitions plus our measured noise, not a tested result.
- **Make identical edits get identical rewards.** Cache rewards by a canonicalized diff/AST hash within a step, and ideally across steps. Groups of the same edit then become exactly zero-variance and yield zero gradient, instead of noise gradient.
- Diversity levers that exist and are cheap, in rough priority:
  1. LR 1e-5 to 2e-5 with warmup.
  2. `num_generations` 16, e.g. 2 prompts x 16 or 4 x 16 if memory allows. This raises the chance a group contains a different edit.
  3. Real prompt diversification: vary edit-focus hints much more strongly, use several distinct target functions or files, or seed with different previous-best programs. ProRL and DAPO both rely on diverse prompts, and our near-identical prompt makes all 4 groups effectively one group.
  4. `use_adaptive_entropy=True` with `entropy_target≈0.15-0.17`. Avoid a large static `entropy_coef`, given the Entropy Mechanism sensitivity result.
  5. `top_entropy_quantile=0.2`.
  6. Temperature 1.1-1.2. This is my suggestion: none of the sources fetched gives a number for T>1, and too much risks gibberish per DAPO.
- KL (beta>0) is not recommended for fixing collapse: the Entropy Mechanism paper found it stabilizes entropy but degrades performance. ProRL uses KL plus reference resets for *long* runs, which is not our 20-step regime.

### Gaps
- I could not confirm which of these flags exist in TRL 1.20 specifically (docs are `main`). Verify `entropy_coef`/`use_adaptive_entropy` especially, which look newer.
- I did not fetch the full Dr. GRPO or GSPO papers, so their hyperparameters (e.g. GSPO clip ranges) are not given here.
- No source gives temperature >1 recommendations with numbers. The 80/20 paper's temperature analysis was not in the abstract.

## Q3. Handling noisy rewards in RL from execution

### Takeaway
Binary-flip noise of 20-40% is survivable or correctable for math RL. Execution-*timing* noise is a documented, serious problem: the 2026 Meta-FAIR "RL for Code Optimization" paper says raw timing rewards can be swamped by measurement noise and GRPO instability, and it needed a calibrated sandbox plus noise-robust GRPO changes. For us, near-baseline rewards with about 0 test-retest correlation should be treated as zero signal. Either measure more precisely there, with repeats and a median, or quantize the reward so that "within noise band" maps to one constant.

### Cited Findings
**Source cards**
- **Reinforcement Learning for Code Optimization.** Pierre Chambon, Kunhao Zheng, Juliette Decugis, Benoit Sagot, Gabriel Synnaeve, July 2026 (v2 Oct 2026). https://arxiv.org/abs/2607.25970
  - Summary: adding execution time to the reward is "not enough on its own". Measurement noise, reward sparsity and GRPO instability can swamp the signal. The authors fix this with better test design, a calibrated sandbox, a reward composing correctness and speed, and GRPO and evaluation changes for noisy timing.
  - Results: on DMC-Optim, strict top-50% pass@1 goes from 18.0% to 31.3% (Qwen2.5-7B) and from 30.7% to 50.4% (CWM-32B). Under a degraded timing sandbox, "robust optimization RL" gave +100-200% over standard RLVR. Search-result excerpts from the same work say naive raw-duration rewards either fail or trade correctness for speed, and that correctness-plus-speed rewards produce more zero-advantage groups than correctness-only RLVR.
  - Takeaway for us: the closest published analog to our task. Read the full paper for their noise protocol, which the abstract does not specify. — [arXiv](https://arxiv.org/abs/2607.25970); [search excerpt PDF](https://arxiv.org/pdf/2607.25970)
- **Noise-corrected GRPO: From Noisy Rewards to Unbiased Gradients.** Omar El Mansouri, Mohamed El Amine Seddik, Salem Lahlou et al., Oct 2025, ICML 2026 (PMLR 306). https://arxiv.org/abs/2510.18924
  - Summary: models reward corruption as Bernoulli flips, estimates flip probabilities, and debiases the GRPO/Dr.GRPO advantage for unbiased gradients. Uncorrected noise attenuates signal and converges to a strictly worse policy.
  - Takeaway for us: the formulation is binary. The general lesson is that noise shrinks the effective advantage, so it calls for more samples per decision, not a higher LR. — [arXiv](https://arxiv.org/abs/2510.18924); [PMLR](https://proceedings.mlr.press/v306/mansouri26a.html)
- **S-GRPO: Mitigating Think-Answer Mismatch via Noise-Aware Advantage Reweighting.** Shen et al., Aug 2025. https://arxiv.org/abs/2508.05928
  - Summary: noise-aware optimal advantage weights. Standard GRPO "fails to learn under 20% synthetic reward noise" while S-GRPO keeps learning. — [arXiv](https://arxiv.org/html/2508.05928v1)
- **The Climb Carves Wisdom Deeper Than the Summit: On the Noisy Rewards in Learning to Reason.** Ang Lv, Ruobing Xie, Xingwu Sun, Zhanhui Kang, Rui Yan (Tencent / Renmin U.), May 2025. https://arxiv.org/abs/2505.22653
  - Summary: with 40% of rewards flipped, Qwen2.5-7B still goes from 5% to 72% on math, vs 75% noiseless. Rewarding only reasoning-pattern phrases (RPR) also reaches over 70%.
  - Conflict: this contradicts S-GRPO's claim that standard GRPO fails at 20% noise. Likely differences are model family (Qwen's strong priors), task and noise type. Treat robustness claims as model-dependent. — [arXiv](https://arxiv.org/abs/2505.22653)
- **Spurious Rewards: Rethinking Training Signals in RLVR.** Rulin Shao, ..., Nathan Lambert, Hannaneh Hajishirzi, Pang Wei Koh, Luke Zettlemoyer (UW / AI2), June 2025 (rev. Feb 2026). https://arxiv.org/abs/2506.10947
  - Summary: random rewards lift Qwen2.5-Math-7B MATH-500 by 21.4 points, vs 29.1 for true rewards. This does not transfer to Llama3/OLMo2. The mechanism is a GRPO clipping bias that amplifies pretraining-favored behaviors ("code reasoning" rose from 65% to over 90%). The authors advise validating on non-Qwen models.
  - Takeaway for us: small "improvements" in a 20-step Qwen pilot can reflect the policy concentrating on its favourite behaviour rather than reward signal. Compare against a shuffled or random-reward control run. — [arXiv](https://arxiv.org/abs/2506.10947)
- **Adaptive Rollout Allocation / VIP** (arXiv 2602.01601, 2026). Allocates rollouts across prompts to minimize gradient variance under a fixed compute budget. This is related to deciding where to spend repeat evaluations, but it addresses sampling variance, not measurement noise. — [arXiv HTML](https://arxiv.org/html/2602.01601v1)
- TRL's `multi_objective_aggregation="normalize_then_sum"` (GDPO, 2601.05242) normalizes each reward component within the group before summing. It is useful if we split the reward into correctness and speed terms so that the speed term's noise does not swamp correctness. — [TRL docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- With test-retest correlation about 0 near baseline, any advantage computed from near-baseline differences is noise. Remedies, cheapest first:
  1. **Dead-band quantization.** Map |speedup - 1| below the measured noise threshold (e.g. 2-3x the retest std) to a single constant reward, and reward only speedups that clear it.
  2. **Repeat and median, adaptively.** Re-run only candidates that land within about 1 noise-std of a decision boundary (k=3-5), so compute goes where it changes the sign of the advantage.
  3. **Canonicalize and cache** rewards per identical edit (see Q2).
  4. **`scale_rewards="batch"` or `"none"`** so noise in tight groups is not inflated to unit variance.
  5. **Rank-based or tiered rewards**, e.g. {crash, parse-fail, no-change, significant speedup tiers}. These are inherently robust to small timing jitter. This is my suggestion: no fetched source tested rank advantages for timing noise.
- Our 96% candidate-explained variance overall means real differences between edits (crash vs works vs big speedup) dominate. The noise problem is concentrated in the near-baseline band. Fixing only that band keeps most of the signal.

### Gaps
- I found no source specifying a repeat-count or median protocol for timing rewards in GRPO. The Chambon et al. full text likely has it but I did not fetch it.
- I found no noise-robust GRPO variant for *continuous* measurement noise, as opposed to binary flips, and nothing about such variants in TRL.

## Q4. How many GRPO steps small models need on code tasks, and typical batch sizes

### Takeaway
Published recipes use one to two orders of magnitude more samples per step than our 32, and hundreds of steps, though most RL gain arrives early. Expect 20 steps x 32 completions (640 rollouts) to show only format or edit-type shifts, not reliable speed gains. Size the real run to at least 100-200 steps, or raise completions per step.

### Cited Findings
- DAPO: 512 prompts x 16 responses = 8,192 rollouts per step, 16 gradient updates per rollout step. Reached AIME 50 with 50% of R1-Zero-Qwen-32B's steps. Total steps not stated in text. — [DAPO HTML](https://arxiv.org/html/2503.14476v2)
- Entropy Mechanism: 256 prompts x 8 rollouts, 8 updates per rollout. 73% of entropy consumption and 76% of the gain come in the first 200 gradient steps. The first 800 steps give over 93% of the gain. — [arXiv HTML](https://arxiv.org/html/2505.22617)
- TRL LoRA reproduction: 500 steps for SmolLM3-3B. The Qwen3-0.6B recipe uses max_steps 200 with num_generations 16 and grad-accum 8. — [TRL docs](https://huggingface.co/docs/trl/main/en/lora_without_regret)
- TML: for short runs (under about 100 steps) the LoRA LR multiplier rises to about 15x, implying short runs are a distinct regime. — [TML blog](https://thinkingmachines.ai/blog/lora/)
- 1-shot RLVR: a single example suffices for big math gains, with "post-saturation generalization" continuing after training accuracy saturates. Step counts are not in the abstract. — [arXiv](https://arxiv.org/abs/2504.20571)
- ProRL: improvements correlate with training duration (prolonged RL on 1.5B). — [arXiv](https://arxiv.org/abs/2505.24864)
- RL for Code Optimization: Qwen2.5-7B and CWM-32B get real speed gains, but only after a calibrated sandbox and GRPO changes. Step and batch counts are not in the abstract. — [arXiv](https://arxiv.org/abs/2607.25970)

### Inferences
- A 20-step pilot is a reasonable *smoke test* for collapse and reward bugs, but too short to judge LR by reward gain. At safe LRs (nominal 1e-5 to 2e-5 at alpha=64), the learning signal likely needs 100+ steps to clear our noise floor.
- Within the same GPU budget, raising per-step diversity probably buys more than raising LR, e.g. 8 distinct prompt variants x 8 gens, or 4 x 16. The 2e-5 vs 5e-5 result already shows LR mainly trades speed for collapse.
- Monitor `frac_reward_zero_std` and `entropy` as stopping signals. If zero-std exceeds about 50% for several steps, the run is no longer learning. Lower the LR or re-diversify prompts before continuing.

### Gaps
- I found no source giving step counts for GRPO on 3-4B models with execution-speed rewards specifically.
- I did not fetch the 1-shot RLVR full text (steps, batch, LR, entropy coefficient), the Chambon et al. hyperparameters, or practitioner GitHub/Reddit threads, which were skipped for tool budget.
