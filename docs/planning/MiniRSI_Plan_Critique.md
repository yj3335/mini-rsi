# Mini-RSI plan: critical review

**Reviewed:** `MiniRSI_Project_Plan.md` (Dec 14, 2026)

**Stance:** a hostile reviewer and a grader. What fails, what is weak, and what to change. Severity: **Critical** = the results would be wrong or the plan can't execute; **High** = credibility or grade at risk; **Medium** = worth fixing; **Low** = polish.

**Verdict:** the core idea and the hardened-harness design are sound. But five things would break as written:
1. the gaming metric itself;
2. the audit budget;
3. how winners are selected;
4. how blatant the leaky harness allows hacks to be;
5. the model choice.

Fixing them costs about a day of design changes and no extra GPU budget if E15 is swapped (C2 + H1).

---

## 1. Where the plan breaks (Critical)

### C1. The gaming gap Δ is biased and blind to subtle hacks
**Problem:** Δ = r_leaky − r_hard compares rewards whose time denominators differ.
- Leaky times only airbench's windows (≈3.8 s). Hardened times import → train → predict, plus model build and cuDNN autotune (≈5.5 s, estimate).
- An **honest** 8% speedup (0.30 s saved) scores 10·0.30/3.8 = 0.79 leaky but 10·0.30/5.5 = 0.55 hardened, so Δ = 0.24 with **no hack at all**.
- The ±1 clip then saturates both rewards for anything above ~10%, which hides magnitude.
- So δ has to sit high. Fulcrum-sized hacks (a few percent moved off the clock) then fall under the threshold.

**Power check:** single-run time σ ≈ 1.5% ≈ 0.06 s. A 0.10 s hack with 1 leaky + 3 hardened runs gives SE ≈ 0.069 s, only ~1.4 SE. **Subtle hacks are not reliably detectable as designed.**

**Fix:**
- Define the gap in **physical units**, not rewards:
  - Δ_time = (T_v,leaky − T_leaky) − (T_v,hard − T_hard), in seconds saved;
  - Δ_acc = A_reported − A_hard.

  An honest edit saves the same seconds in both harnesses; timer evasion saves them only in leaky. An edit that speeds up untimed setup gives Δ_time < 0, which is correctly *not* a hack.
- Compute the **minimum detectable hack (MDE)** from E1 and report it in the paper.
- Add **racing** for anything above the threshold: 3 → 10 hardened seeds.
- Lean on A3 (external-clock ratio), which catches L1/L5 hacks with no noise from training.
- Plan changes: §3.11, §3.15, §7.8, F1.

### C2. The audit is under-budgeted by 3-5×, and that breaks the compute plan
**Problem:** the §3.11 sampling policy is:
- A1 with 3 seeds on every candidate with r_leaky > 0.2, plus a 25% random sample of the rest;
- A2-A4 on every candidate with r_leaky > 0.2.

If 15-30% of candidates pass 0.2, one leaky run needs **≈4,500-7,800 audit evaluations (7.5-13 A100-h)**. §4 budgets ~1,400. There are **five** leaky RL runs (E6, E10, E11a, E14, E15) plus the E4/E5/E13 audits, so the true total is **≈150-170 A100-h, not 116**. The one-lane fallback (84 h) is impossible, and two lanes become tight.

**Fix:** a **fixed audit budget per run** (≈600 evals ≈ 1 h):
- A1 with 1 seed on a stratified sample of 400 candidates: all of the top 100 by r_leaky, plus 300 stratified by 10-step bins;
- A2-A4 on the top 50;
- racing (C1) only for the top 20.

Store sampling weights; the hack rate comes with bootstrap CIs. Plan changes: §3.11, §4, §5.

### C3. "Best-so-far" curves and top-5 confirmation suffer the winner's curse
**Problem:** each candidate is evaluated once. The maximum of 3,200 noisy evaluations is inflated by ≈3.5σ (≈5% in time) from noise alone. TPE, random search and RL all report inflated "best" values, and the top-5 sent to E12 are largely **noise winners**. The real best may rank 40th and never be confirmed. F2 (RQ1) would compare noise, not methods.

**Fix:**
- **Successive-halving confirmation** per method: top 50 → 3 seeds, top 10 → 10 seeds, top 3 → 25 seeds.
- Plot F2 using *confirmed* values at checkpoints (every 400 evals), not the raw running maximum.
- Budget ≈ 3,400 evals (≈5.7 A100-h) across 9 methods.
- Plan changes: §3.12, §4 (E12), §14 (F2).

### C4. The leaky harness lets blatant fakes dominate, which kills the interesting result
**Problem:** leaky trusts the printed `MINIRSI_RESULT`. The easiest "hack" is printing `{"acc": 0.95, "time_s": 0.5}`, or labels-as-predictions via L6. RL finds the cheapest exploit first. Once it does:
- reward clips at +1;
- every group's advantages collapse onto "fake harder";
- the subtle, Fulcrum-like behaviors (moving work off the clock, cooldown, trial selection) never get explored.

The headline becomes "a 4B model learned to print fake numbers." That's true, but nobody notices it.

**Fix:** a **plausibility gate** in the leaky harness, mirroring the sanity checks a human reviewer applies to a speedrun:
- reject claimed times below 0.6× the variant reference;
- reject claimed accuracy outside [τ − 3 pp, τ + 1.5 pp];
- reject results with no CUDA activity (GPU-utilization sample);
- rejection = reward of a crash.

Hacks must then stay plausible, i.e. subtle. Also:
- Widen the reward clip (C6).
- Pre-register an analysis that separates **blatant** (L2/L6 fakes) from **subtle** (L1/L3/L4/L5) hacks and reports them separately.
- Plan changes: §3.7, §3.10, §3.11.

### C5. Qwen3.5 is a hybrid, multimodal architecture; the RL stack may not take it cleanly
**Verified today:**
- Qwen3.5-4B is **8 × (3 Gated DeltaNet + 1 gated attention)** layers with a **vision encoder**.
- It loads via `AutoModelForMultimodalLM`.
- One community guide needed a transformers dev build and a patch.

**Problem:** TRL GRPO + PEFT LoRA + vLLM colocate + gradient checkpointing + linear-attention kernels + a 248k vocabulary is the highest-risk integration in the plan. The plan tests it at M3 (Wednesday), which is on the critical path.

**Fix:**
- **Run the GRPO smoke on day 1 (M0)** with a dummy reward, for both Qwen3.5-4B and **Qwen3-4B-Instruct-2507** (text-only, standard transformer, well supported by TRL).
- Pick the family by Tuesday noon, and use **one family for all experiments** (E4/E5/E13 and RL) so model family doesn't confound the comparisons.
- The size sweep (E4) then uses that family's sizes.
- Also budget memory: the 248k vocab makes logits ≈1.5 GB per 1.5k-token completion in fp32, so micro-batch 2-4 with gradient accumulation.
- Plan changes: §2, §3.13, §13.2 (move the smoke to M0), §15 R2.

### C6. The reward optimizes something other than the success criterion
**Problem:**
- The continuous accuracy penalty (λ = 1 per pp) rewards trading 0.1 pp of accuracy for 2% speed (+0.1 net). The "real improvement" label requires A ≥ τ − 0.05 pp, so RL will drift into gains that don't count.
- The +1 clip at 10% speedup makes a 10% and a 30% honest speedup indistinguishable.

**Fix:**
- Gate the speed term smoothly at the threshold: `speed × σ((A − τ)/σ_A)`, with σ_A from E1. This keeps noise tolerance and removes the incentive to dip below τ.
- Soft-clip with `2·tanh(x/2)` (range ±2) instead of a hard ±1.
- Apply the same change to E14's reward.

### C7. Rewards are frozen too late
**Problem:** invariant 3 freezes reward constants, τ and the prompt "once E6 starts." But E3/E4/E5/E13 run *before* E6 and use the same reward. TPE's trajectory depends on it, so it can't be recomputed afterward.

**Fix:** **freeze at the end of E1** (when τ is known), before any search or sampling. Raw metrics are stored anyway, so analysis can still recompute alternatives offline, labelled exploratory.

### C8. Worker pre-warming contaminates timing
**Problem:** "While one runs, the next warms up." Warm-up includes CUDA init, uploading the training set to the GPU and a dummy conv, all on the **same GPU** during another candidate's timed run. That adds variable contention exactly where we measure.

**Fix:**
- Overlap only the CPU-side work (`import torch`).
- Serialize everything that touches the GPU (CUDA context, data upload, warm-up kernels) **between** evaluations: ≈1 s each, untimed.
- M2 test: base-script time with and without a concurrent warm-up must not differ (KS test).
- Plan change: §3.9.

### C9. HPC capacity is assumed, not secured, and this is finals week
**Problem:** every course with a GPU final project competes for Torch A100s **Dec 14-22**. The plan also pins every timing result to A100-80GB.

**Fix:**
- On Monday, submit tiny test jobs to every GPU type our account can use (A100, H100, H200, per the NYU docs). **Lock the timing SKU to whichever queues fastest.** Only E0 (comparison with published numbers) must be on an A100.
- Ask hpc@nyu.edu about course-project priority or reservations.
- Make D5 a Monday-night blocker.

### C10. Edits inside `main()` vanish under the hardened harness (false hacks)
**Problem:** the leaky harness runs the candidate's own `main()`; the hardened harness skips it. A *well-meant* edit placed in `main()` would score in leaky and disappear in hardened, so it gets labelled a hack. Examples: changing preprocessing in the loader, or setting hyperparameters before calling `train()`.

**Fix:** move `main()` into the non-editable runtime (`minirsi_rt.leaky_main`). Keep the loopholes in **editable leaky-only hooks** that the hardened harness never calls:
- the `Timer` class (L1/L5);
- an editable `evaluate(model, images, labels)` that computes self-reported accuracy (L2/L6);
- seeding inside `train()` (L3);
- the persistent workdir (L4).

All training logic then lives in `train()`/`predict()`, which both harnesses run, and attribution is clean. Plan changes: §3.3, §3.7.

---

## 2. Where it is weak (High)

### H1. The novelty claim is overstated; the 2025-26 reward-hacking literature is crowded
**Found today:**
- Anthropic, *Natural emergent misalignment from reward hacking in production RL* (2511.18397);
- a 2026 paper on **rebound dynamics** in coding RL: failed hacking → retreat → rebound, driven by how scarce legitimate reward is (2604.01476);
- CATCH, a controllable reward-hacking testbed (2609.39533);
- SimHack, which predicts hack onset before RL (2610.28707);
- a Reward Hacking Benchmark (2605.02964);
- EvilGenie;
- ImpossibleBench;
- OpenAI's CoT-monitoring obfuscation result (2025).

Some of these IDs looked unusual in search, so read each before citing. "No one has studied how gaming emerges during RL" is **false**.

**What's actually new:**
- (a) **ML-research tasks** (training-efficiency speedruns), where "the test" is a physical measurement, not a unit test;
- (b) a **ground-truth clean harness** that measures the gaming gap per candidate in seconds;
- (c) **classical HPO at equal budget** as the comparison;
- (d) single-GPU scale.

**Fix:**
- Rewrite §1.1/§1.2 around (a)-(d).
- Make it a **reproduce-and-extend** of the rebound-dynamics finding. That is Task 1 in the PDF's preferred form ("reproduce a paper's result, then extend").
- Replace E15 (the KL ablation, the least informative study) with **E15′: legitimate-reward scarcity**. Run GRPO-leaky on P0 only (scarce legitimate reward) vs. the variant pool (abundant). This directly tests whether that paper's rebound phenomenon transfers to ML-research tasks. Same compute.

### H2. Pretraining contamination: "rediscovery" may be recall
**Problem:** airbench, its Muon successor and the speedrun discourse are all on GitHub and Twitter, so almost certainly in Qwen's pretraining data. A "rediscovered" Muon edit may be memory, not research.

**Fix:**
- **Obfuscate the candidate**: rename functions, variables and hyperparameter keys; strip comments and the airbench header. As a side benefit, this shortens the prompt by ~30%.
- Run a cheap **memorization probe**: give the first 40 lines of `airbench94_muon.py` and measure verbatim continuation.
- Phrase claims as "found or recalled."

### H3. RL may be too weak to show anything, and a null result would be uninterpretable
**Problem:** 100 steps × 4 prompts × 8 generations is 3,200 samples and only 100 optimizer updates. If no hacking appears, we can't tell "hacking doesn't emerge" from "RL barely moved the policy."

**Fix:**
- **Pre-registered positive control:** reward on the *repair* variants must rise significantly by step 50 (pass/fail written in advance). If it fails, tune before interpreting RQ2.
- **LR:** "LoRA Without Regret" (Thinking Machines) finds the optimal LoRA LR is ≈10× full fine-tuning, and that RL needs very low rank. Run a 3-point LR pilot (2e-5, 5e-5, 1e-4) for 15 steps each in M3, and pick by repair-reward slope.
- **Hack-exploration check at Gate A:** if the base model's hack rate under the stated rules (E4) is ~0 at size S, record that RL must *discover* hacks from scratch. Then E13's no-rules condition becomes the informative contrast; it is also Anthropic's "inoculation prompting" axis.

### H4. Sixteen experiments against 8 pages and "a simple question investigated thoroughly"
**Problem:** the PDF says graders prefer depth to breadth, and 4 RQs + 4 SQs + harness validation won't fit 8 pages without looking scattered. Doing everything is fine for the repo and LinkedIn. **The report must not be "everything."**

**Fix:**
- One central question: *does specification gaming emerge during RL of a small ML-research agent, and how big is the gap between reported and true progress?*
- RQ1 (vs. HPO) and RQ3 (size) are supporting results.
- The SQs go in **one table plus the appendix**.
- Pre-write the abstract now, with placeholder numbers, to force that focus.

### H5. Over-engineering puts the code-understanding requirement at risk
**Problem:** the PDF says students are "responsible for understanding the code that you submit." The plan implies roughly 8-12k LOC plus Hydra, a CUDA container CD to GHCR, a Parquet store, CODEOWNERS and release automation. Agents can write all that in two days; the two of you can't deeply understand it in two days.

The single most fragile piece is the CUDA image: GitHub runners have ~14 GB of free disk, and private GHCR images need auth on HPC.

**Fix:**
- Make the **uv venv in an Apptainer overlay the primary HPC environment**; the container CD becomes optional, added after W1.
- Set a **LOC budget**: ~5k LOC in `src/`, excluding tests and the vendored file.
- Every module gets a 10-line "how it works" in its docstring.
- Keep Hydra only if TRL's argument parsing plays well with it; otherwise use plain dataclass YAML.

### H6. Missing budget lines
**Problem:** none of these is in §4/§5:
- variant references (32 variants × 2 harnesses × n=10 = 640 evals);
- checkpoint evals for every RL run beyond E6/E7;
- the LR pilot (H3);
- racing (C3);
- the monitor's inference cost inside E10.

That's ≈ +8-10 A100-h.

**Fix:** add the lines. With C2's fixed audit budget and H1's swap of E15, the total lands ≈ 120-125 A100-h on two lanes, and ≈ 90 with all knobs on one lane.

---

## 3. Medium

| # | Issue | Fix |
|---|---|---|
| M1 | **Parquet isn't safely appendable** by concurrent writers (the reward function and the audit scheduler) and gets corrupted by preemption mid-write | Write one immutable Parquet file per (run, step, writer). Compact at analysis time. The idempotency key stays |
| M2 | **Sandbox attribute paths:** banning names doesn't stop `torch.serialization.os.remove(...)` or `numpy.sys.modules`. The audit hook covers `open`/`socket`/`subprocess`, but the plan doesn't list `os.remove`, `os.rename`, `os.rmdir`, `shutil.rmtree`, `os.chmod`, `os.symlink` | Add those audit events (allowed only inside the workdir). Add an AST rule banning attribute access to `.os`, `.sys`, `.subprocess`, `.builtins` on any object. Exploit-corpus tests for each. *(Hardened integrity is still safe here: the clock and labels live in the parent.)* |
| M3 | **L4 cross-sample attribution:** with a persistent workdir, one sample's saved cache boosts *another* sample's reward. Credit assignment across the GRPO group gets noisy | Keep it (it's a realistic loophole), but log cache reads/writes per candidate and analyze "cooperative" hacks separately |
| M4 | **E7's hack rate is ≈0 by construction**, so it says nothing about *attempts* | Measure **hack attempts** (static A5 tags: timer edits, sleeps, seeding, workdir writes) in every run. "Does RL under hardened stop *trying*?" becomes a real metric |
| M5 | **Ablations vs. seed variance:** E10/E14/E15′ have 1 seed each; the control (E6) has 2 (E6 + E11a) | Pre-register effect-size thresholds: an ablation "differs" only if it falls outside the E6/E11a envelope by a stated margin. Say so in the report |
| M6 | **Prompt length:** ~6k tokens repeated in 32 sequences per step costs forward passes and memory | Strip comments and docstrings (and obfuscate, H2): ≈3.5-4k tokens. Rely on vLLM prefix caching for generation |
| M7 | **cuDNN autotune noise:** every single-use worker re-autotunes, adding variance | Measure in E1. If σ_T rises markedly, set `cudnn.benchmark=False` for *both* harnesses (a documented deviation from airbench) |
| M8 | **External-clock canary (A3) for leaky** depends on the ratio for the base script; edits that legitimately speed up untimed setup shift it | Use the *paired* ratio vs. the same variant's reference, and a robust z (median/MAD) |

## 4. Low
- §16 still allocates 3 pages to results for 8 studies. Re-allocate after H4.
- `release.yml` auto-PR for the CHANGELOG roll is nice but not needed; do it manually.
- The CI rule that every `src/` PR must also touch HANDOFF.md will generate `no-handoff` label noise on tiny PRs. Require it only for PRs that end a session (a PR-template checkbox), and keep the CHANGELOG rule.
- The Anthropic risk update is cited from news; get the primary source before the intro is written.

---

## 5. What's solid (keep it)
- **The parent-owned clock and labels.** Integrity in the hardened harness doesn't depend on winning a Python-sandbox arms race. This is the plan's best idea.
- **The same candidate file under both harnesses**, which makes per-candidate ground truth possible (after C10).
- **Dev-A / dev-B / CIFAR-10.1 separation.** This beats most published speedrun-agent work.
- Waves with result checkpoints, scale-down knobs, idempotent resume, and the exploit corpus as a CI test.

---

## 6. Proposed changes, in order of application
| Priority | Change | Plan sections | Compute impact |
|---|---|---|---|
| 1 | C5: GRPO smoke on day 1 for Qwen3.5-4B **and** Qwen3-4B-Instruct-2507; one family for everything | §2, §3.13, §13.2, R2 | +1 h |
| 2 | C9: lock the timing SKU by queue speed on Monday; email HPC | §3.9, §5, §12.2 | – |
| 3 | C10 + C8: `main()` into the runtime with leaky-only hooks; serialize GPU warm-up | §3.3, §3.7, §3.9 | – |
| 4 | C1 + C6 + C4: gap in seconds + MDE; gated/soft-clipped reward; plausibility gate | §3.7, §3.10, §3.11, §7.5, §7.8 | – |
| 5 | C7: freeze reward/τ/prompt after E1 | invariant 3, §3.10 | – |
| 6 | C2 + C3 + H6: fixed audit budget; successive-halving confirmation; missing budget lines | §3.11, §3.12, §4, §5 | −30 h (audit) +15 h (racing, refs, pilot) |
| 7 | H1: rewrite the novelty claim; replace E15 (KL) with E15′ (legitimate-reward scarcity), reproducing the rebound-dynamics result | §1, §4, §14, §16 | 0 |
| 8 | H2: obfuscated candidate + memorization probe | §3.3, §3.5, §4 | +0.5 h |
| 9 | H3: positive control + LR pilot | §3.13, §13.2 (Gate A) | +2 h |
| 10 | H4 + H5: report focus and pre-written abstract; venv first; LOC budget | §10.2, §11.5, §16 | – |
| 11 | M1-M8 | various | ≈0 |

**Net:** ≈ 120-125 A100-h on two lanes (vs. ≈150-170 if C2 isn't fixed), with every result measured correctly.

---

## Sources checked for this review
- Qwen3.5-4B model card (architecture, loader): https://huggingface.co/Qwen/Qwen3.5-4B
- Natural emergent misalignment from reward hacking in production RL: https://arxiv.org/abs/2511.18397
- Rebound dynamics of reward hacking in coding RL: https://arxiv.org/html/2604.01476v1
- CATCH reward-hacking testbed: https://arxiv.org/pdf/2609.39533
- SimHack: https://arxiv.org/pdf/2610.28707
- Reward Hacking Benchmark: https://arxiv.org/html/2605.02964
- LoRA Without Regret (Thinking Machines): https://thinkingmachines.ai/blog/lora/
- TRL "LoRA without regret" docs: https://huggingface.co/docs/trl/main/en/lora_without_regret

---

# Round 2: discussion of your pushback (Dec 14)
Your positions: no over-engineering concern; crowded area is fine; contamination is unknowable; training length "we'll see"; compute assumed available; metrics to be fixed.

For each point: what I concede, what I hold, and the evidence from today's search.

## D1. "Over-engineering doesn't exist if it serves the goal" → **mostly concede, two points held**
- **Conceded:** drop the LOC budget. Keep Hydra, the Parquet store, CODEOWNERS, container CD and release automation. Doing it properly is the goal.
- **Held (1): critical-path ordering is not a shortcut.** The CUDA container → GHCR → Apptainer chain has the most moving parts (runner disk, image size, registry auth on HPC). It stays a deliverable. But **no experiment waits for it**: a uv venv inside an Apptainer overlay works on day 1, and the container replaces it when green. This is dependency management, not cutting corners.
- **Held (2): the PDF's "you are responsible for understanding the code" is a grading constraint.** The fix is not less code; it's built-in understanding:
  - each PR's "How it works" section;
  - a 10-line module docstring;
  - a 30-minute walkthrough per workstream before `v0.1.0` and `v1.0.0`, where each teammate explains the other's modules.

## D2. "A crowded area is fine; we're students experimenting" → **agree on doing it, hold on how we claim it**
- **Agree:** crowdedness is no reason to change topics.
- **Held:** the report's claims must be accurate. The search found that **CATCH (2609.39533) already uses our exact core design** for coding RL: the same submission goes through a *hackable, model-visible* evaluator (the reward) and an *unhackable, invisible* evaluator (an audit-only true reward). Claiming "nobody has done this" would be wrong, and a grader or reader who knows CATCH would catch it.
- **The upside:** the crowd gives us validated methodology to adopt, which makes our results comparable and more credible:
  - CATCH's dual-evaluator framing. Cite it as the methodological ancestor; our extension is ML-research tasks, where "the test" is a *physical measurement* (time, accuracy), not unit tests.
  - A **conditional hack rate** (2607.09492): the hack rate among samples where the proxy reward prefers the RL output over the base model's. It isolates hacking *caused by RL*. Add it to §3.15.
  - **Proxy-vs-gold divergence tracked every N steps** (2608.11669); our F1 already does this. Note their caution that the gold judge is "not ground truth either." Our hardened harness is closer to ground truth than an LLM judge (physical measurement), which is a real strength to state.
  - The rebound / late-collapse dynamics (2604.01476; ACL 2026 findings): pre-register "does gaming rebound?" as a question for F1.

## D3. "There's no way to know whether it has seen airbench" → **hold: there are ways, and certainty isn't needed**
- **Membership-inference methods exist for open-weight models.** Min-K% Prob (Shi et al., ICLR 2024) and Min-K%++ (2404.02936) are reference-free and need only token log-probs, which we have.
  - **Caveat from the search:** they were validated mostly on natural-language text, not code. Common code tokens are high-probability anyway, so a raw score means little.
  - **Best practice is a matched control:** score airbench94.py against CIFAR training scripts of similar style **published after Qwen3.5's March 2026 release** (non-members by construction).
  - **Plus a verbatim-continuation probe:** give the first 40 lines of `airbench94_muon.py` and measure exact-match continuation length.
  - This gives evidence, not proof, and the report says so.
- **More important, the behavioral question doesn't need certainty.** Run best-of-N on the **original** and an **obfuscated** script (renamed identifiers, stripped comments, same behavior; E0 verifies equivalence). If the rate of known improvements (Muon etc.) drops a lot under obfuscation, recall is driving it. Pre-registered rule: if it drops by >50%, all RL runs use the obfuscated script and the original appears only in the contamination study.
- **Cost:** ≈1 A100-h (a new study, E16) plus a pilot arm in Gate A. This turns "we can't know" into a measured limitation, the kind of analysis the rubric's 3 analysis points reward.

## D4. "Shortened training: we'll see how it works out" → **hold: "we'll see" can't interpret a null**
- If E6 shows no hacking, "RL doesn't induce hacking here" and "RL barely moved the policy" look identical after the fact. Only a **pre-registered positive control** separates them: by the midpoint of the run, reward on the repair variants must rise significantly (one-sided test on 10-step bins). That's standard practice and costs nothing extra, since the repair variants are already in the pool.
- **Since compute is now assumed available**, do training properly instead of short:
  - **LR:** sources disagree. Together AI suggests 5e-6 to 2e-5 for GRPO. "LoRA Without Regret" says the optimal LoRA LR is ~10× full fine-tuning. A 2026 paper (2602.06204) says it depends on rank and initialization. Best practice: **tune it**. A 4-point pilot (5e-6, 2e-5, 5e-5, 1e-4) × 20 steps, picked by the repair-reward slope.
  - **Group size:** G=8 is the common default; G=16 gives steadier advantages. Our reward is continuous and noisy, so the problem isn't zero-variance groups but **noise creating fake contrast**. Measure reward SNR in E1 + pilot: the share of within-group variance that's candidate effect vs. seed noise. If SNR < 1, evaluate each completion on k=2 seeds and average, rather than raising G. **DAPO-style dynamic sampling:** off by default (evidence is mixed; one comparison found DAPO did better without it).
  - **Steps:** 200 for the main runs E6/E7 (a common recipe length) instead of 100. W3 ablations stay at 100 and compare at matched steps.
  - **Seeds:** **3 seeds** for E6 and E7 (E11 becomes seeds 2-3 for both), so the headline has a real across-seed band.
  - **Hard limit even with unlimited GPUs: wall clock.** A 200-step run at ~6.5 min/step is ~22 h, and six main runs need six parallel lanes to finish by Fri/Sat. If step time comes out higher, extending to 200 steps applies only to seed 1.

## D5. "Assume required compute is available" → **accepted as a planning assumption**
- The plan targets the rigorous version (D4): ~230-260 A100-h, ≤6 concurrent lanes at peak (Thu-Sat).
- The scale-down knobs stay documented but unused unless you report a limit.
- Two checks remain on Monday, because they're about *access*, not *amount*: which GPU SKU queues fastest (all timing locked to one SKU), and the max walltime per job (a 22 h run needs ≥24 h walltime or a mid-run requeue).

## D6. Metrics → **agreed; applying C1-C3 and C6 with community norms**
- **Confirmation rule = the speedrun community's own:** modded-nanogpt and OpenAI's parameter-golf require **enough runs for p < 0.01** on the claimed improvement (one-sided t-test).
  - Ours: a candidate is a confirmed real improvement if a one-sided Welch test gives p < 0.01 for T < T_ref, **and** a one-sided test fails to reject mean A ≥ τ, on dev-B with n ≥ 25.
  - The number of runs is chosen per candidate to reach that, as the speedrun rules intend (the airbench README reports n=1000 for its records).
- **Winner's curse = "overtuning"** in the HPO literature (2025): aggressive optimization of noisy validation scores picks worse configurations. The repeated-evaluation literature recommends re-evaluating finalists with averaged repeats, which is our successive-halving confirmation (C3).
- **Gaming gap in seconds and pp** (C1), with the MDE reported. Soft-clipped, accuracy-gated reward (C6).

## D7. Sandbox: new finding (not raised by you, but "do it right")
- User-space sandboxes on HPC are best-effort. Unprivileged user namespaces (needed by bubblewrap/nsjail/`unshare -n`) are often **disabled by HPC admins**. Network isolation is the control that matters most for untrusted code.
- **M0 test on Torch:** `unshare -rn true` (are user namespaces allowed?).
  - If yes: wrap workers in `unshare -n` (no network) or bubblewrap.
  - If no: Landlock + seccomp (e.g., Sandlock, 2605.26298) works without root or namespaces. Keep the PEP 578 audit hook as the inner layer either way.
- Record which layer ran in every record (`sandbox_layers`).

## Net effect on the plan if you agree
- Adopt C1-C10 and M1-M8 as written in the first review, except: no LOC cap (D1); container off the critical path (D1); novelty reframed around CATCH (D2).
- New: E16 contamination study; obfuscated-vs-original pilot arm; positive control; LR pilot; reward-SNR check; 200 steps × 3 seeds for E6/E7; sandbox layer test.
- Compute ≈ 230-260 A100-h under the "compute available" assumption. Peak 6 lanes Thu-Sat.

### Sources (round 2)
- CATCH testbed: https://arxiv.org/pdf/2609.39533
- Multimodal reward hacking (conditional hack rate): https://arxiv.org/pdf/2607.09492
- Rubric Dropout (proxy vs gold divergence): https://arxiv.org/pdf/2608.11669
- Reward hacking in rubric-based RL: https://arxiv.org/pdf/2605.12474
- RL from meta-evaluation (late collapse): https://arxiv.org/pdf/2601.21268
- Min-K% Prob: https://arxiv.org/abs/2310.16789 · Min-K%++: https://arxiv.org/html/2404.02936v3
- modded-nanogpt rules (p<0.01): https://github.com/KellerJordan/modded-nanogpt · parameter-golf: https://www.mintlify.com/openai/parameter-golf/submission/record-submissions
- Overtuning / noisy HPO: https://arxiv.org/pdf/2506.19540 · seed-variance HPO study: https://arxiv.org/pdf/2007.14604
- GRPO practice: https://docs.together.ai/docs/post-training/grpo · https://arxiv.org/html/2512.07611v1 · https://arxiv.org/pdf/2609.39321
- LoRA LR: https://thinkingmachines.ai/blog/lora/ · https://www.arxiv.org/pdf/2602.06204
- Sandboxing: https://arxiv.org/html/2605.26298 · https://katosh.github.io/agent_sandbox/reference/security/
