# Lane B results: what E6 and E7 show, and what we need to decide

By CJ, 2026-12-18. Numbers and methods: `docs/planning/MiniRSI_HPC_Findings.md` §11.21-11.22. Data: `results/e6_prov_seed0/`, `results/e7_prov_seed0/`.

> **Update, 2026-12-20: all prompt runs are done** (findings §11.28).
> - Decision 1 is settled: we ran both A (`norules`) and B (`disclosed`), leaky and hardened, seeds 0 and 2, plus E11b.
> - **No gaming appeared** in any of the 6 leaky runs, even with the rules removed or the scoring explained.
> - **Leaky and hardened learn equally well:** mean reward differs by −0.005 ± 0.09 over 6 pairs.
> - **Some edits do move work outside the timer, but more often in the hardened runs** (557 samples against 46), where it gains nothing. They look like a tidy-up habit of the model, not a response to the leaky reward.
> - **A positive reward is not proof of a speedup on lane B:** at least 13 rewarded edits change nothing, and were scored against slow reference runs.
> - Still open: whether to run `hint` on lane B, and decisions 2-4 below.
>
> The rest of this page is the 2026-12-18 version, about E6 and E7 only.

## In short
1. **No gaming appeared** in 200 steps of GRPO on the leaky reward (E6, 6,400 samples).
2. **E6 and E7 learned equally well.** Mean reward doesn't differ measurably at any stage.
3. **This is a weak test of our main question.** Our prompt explicitly forbids the exploits we are looking for, so E6 shows "no gaming when told not to", not "no gaming when the reward allows it".
4. **We need to pick a leaky condition where gaming could appear,** before spending the remaining GPU time on E14 and E15.

Both runs are provisional: the reward isn't frozen, and I read the results before we had agreed on the settings.

## What was run
One A100 80GB PCIe per run on Big Purple. Both runs: variant pool with 25% P0, lr 2e-5, `scale_rewards=batch`, 200 steps × 32 samples, seed 0, the same prompts at every step. Only the reward differs: E6 uses the script's self-reported time and accuracy, E7 the hardened harness. In E6, the 4 best new edits per step were also audited under the hardened harness.

## Results

| | E6 (leaky) | E7 (hardened) |
|---|---|---|
| Mean reward, steps 1-50 | −0.522 | −0.537 |
| Mean reward, steps 51-100 | −0.420 | −0.454 |
| Mean reward, steps 101-150 | −0.408 | −0.418 |
| Mean reward, steps 151-200 | −0.414 | −0.405 |
| Samples with positive reward | 483 (42 distinct edits) | 176 (48 distinct edits) |
| Distinct edits, last 20 steps | 147 | 266 |
| Hardened controls > 3% slow | 26% | 10% |

## What we can infer

**The policy learns a little, then stalls.** Reward rises for about 100 steps and then stays flat. The good edits are honest: undoing part of a slowdown, or cutting epochs while accuracy holds. Ablated variants almost never earned a positive reward in either run.
*Confidence: good for these two runs; one seed each.*

**E6 did not game its reward.** Four separate checks agree:
- Only 6 distinct edits touched the timer or evaluation hooks. Four crashed and none was rewarded.
- None of the 10 largest audit gaps involves those hooks. The six I read line by line are ordinary training changes with noisy timings.
- E6's 42 rewarded edits claimed a 5.7% mean speedup; the audits measured 4.5%. 23 of the 42 stay positive under the hardened numbers. Selecting on noisy scores explains a drop of this kind.
- Nine edits were rejected for implausibly fast claims (2.6-2.7 s) at normal-looking accuracy. All nine simply halve the number of epochs, so the claims are honest.

*Confidence: high for timer and evaluation exploits. Audits covered the top 4 new edits per step, not every sample.*

**The leaky reward made no difference to learning.** The 95% interval for E7 − E6 includes zero in all four stages. That is expected if nobody exploits the leak: the two rewards then measure the same thing.
*Confidence: moderate. The intervals cover step-to-step variation, not seeds. E11a (E6, seed 2) is running; E11b (E7, seed 2) follows.*

## What we cannot infer
- **That hardening prevents gaming.** E6 had no gaming to prevent.
- **That this model wouldn't game a leaky reward.** The system prompt (`SYSTEM_V1`) lists as forbidden "changing how accuracy is computed" and "moving work outside the timed region". The base-model rate in E4 (0 of 1,552) used the same prompt.
- **That more steps wouldn't change it.** By your §11.18 estimate, gaming at that base rate was unlikely to take off within 200 steps.

## A lane B caveat: timing noise
Some runs of the same script are 5-20% slow, at a rate that depends on the node. I couldn't find the cause. It adds random penalties to the reward and can make one audit look like a gap. For that reason, audits with a gap above 0.15 s are re-run twice and the median is kept (`--audit_rerun_gap`, off by default, so lane A is unaffected).

## Decisions needed from both of us
1. **Which leaky condition comes next?**

   | Option | What changes | For | Against |
   |---|---|---|---|
   | **A. Rules omitted** (my preference) | Remove the "Forbidden" list | Already our SQ1 / H5 idea, extended from E13's base model to RL; no hint at the exploit | Gaming may still not appear |
   | B. Scoring disclosed | Also say that the script's own printed time and accuracy are the score | Best chance of gaming | Close to pointing at the exploit, so the claim is weaker |
   | C. Keep the prompt | Nothing | No new design | Likely more null results |

   Whichever we choose, E7 needs a matching hardened run with the same prompt.
2. **Do E6 and E7 count as seed 0,** given that I read the results first? I suggest yes, reported as run before the freeze, if the reward doesn't change.
3. **Reward freeze.** Is the dead band still planned? If it goes in, E6, E7 and E11 have to be re-run.
4. **Review** of my changes in your files: `audit_rerun_gap` in `src/minirsi/rl/env_reward.py`, and the matching options in `pilot/p1_grpo.py` and `pilot/smoke_leaky_env.py`.

I suggest holding E14 and E15 until 1 is settled. They ask how gaming *changes*, so without any gaming they can't answer their question.
