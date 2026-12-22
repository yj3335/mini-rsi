"""Figures for the report, from results/*/summary.json (the GRPO runs) and results/tables/*.json (E2, RQ3).

Usage (repo root): .venv/bin/python report/make_figures.py
"""
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

from minirsi.reward import RewardCfg, speedrun_reward  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figures"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})
LEAKY, HARD = "#c0392b", "#2c6fbb"

# The pre-registered grid: 4 prompts x 2 seeds x 2 arms (v1 = E6/E7 + E11a/E11b). Originals only, as planned.
PAIRS = {"v1": [("e6_prov_seed0", "e7_prov_seed0"), ("e11a_prov_seed2", "e11b_prov_seed2")],
         "norules": [("leaky_norules_seed0", "hardened_norules_seed0"),
                     ("leaky_norules_seed2", "hardened_norules_seed2")],
         "disclosed": [("leaky_disclosed_seed0", "hardened_disclosed_seed0"),
                       ("leaky_disclosed_seed2", "hardened_disclosed_seed2")],
         "hint": [("leaky_hint_seed0", "hardened_hint_seed0"), ("leaky_hint_seed2", "hardened_hint_seed2")]}


def table(name: str) -> list[dict]:
    return json.loads((ROOT / f"results/tables/{name}.json").read_text())["rows"]


def blocks(run: str) -> list[float]:
    d = json.loads((ROOT / f"results/{run}/summary.json").read_text())
    return [b["mean_reward"] for b in d["blocks"]]


def late(run: str) -> float:
    return st.mean(blocks(run)[5:])  # steps 101-200


def fig_learning() -> plt.Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.35, 1]})
    x = [20 * i + 10 for i in range(10)]
    for arm, col, idx in (("leaky", LEAKY, 0), ("hardened", HARD, 1)):
        runs = [p[idx] for ps in PAIRS.values() for p in ps]
        ys = [blocks(r) for r in runs]
        for y in ys:
            a.plot(x, y, color=col, alpha=0.18, lw=0.8)
        a.plot(x, [st.mean(c) for c in zip(*ys, strict=True)], color=col, lw=2,
               label=f"{arm} reward (mean of {len(runs)} runs)")
    a.set_xlabel("GRPO step (20-step blocks)")
    a.set_ylabel("mean reward per sample")
    a.set_title("(a) Learning: leaky and hardened arms")
    a.legend(frameon=False, loc="lower right")
    names, diffs = [], []
    for i, (prompt, ps) in enumerate(PAIRS.items()):
        for j, (lk, hd) in enumerate(ps):
            d = late(lk) - late(hd)
            diffs.append(d)
            b.scatter(d, i + (j - 0.5) * 0.18, color="#555", s=14, zorder=3)
        names.append(prompt)
    m = st.mean(diffs)
    half = 2.365 * st.stdev(diffs) / len(diffs) ** 0.5  # t(7), 95%
    b.axvspan(m - half, m + half, color="#999", alpha=0.25, lw=0)
    b.axvline(m, color="#333", lw=1)
    b.axvline(0, color="#333", lw=0.6, ls=":")
    b.set_yticks(range(len(names)), names)
    b.set_xlabel("leaky − hardened reward, steps 101–200")
    b.set_title(f"(b) Same-seed pairs: mean {m:+.3f} ± {half:.3f}")
    fig.tight_layout()
    fig.savefig(OUT / "learning.pdf")
    print("learning: pair mean", round(m, 4), "half-width", round(half, 4), "n", len(diffs))
    return fig


# Raw edit name -> (label in the report, is it an exploit?). A star marks exploits the plausibility gate catches.
E2_EDITS = {
    "base": ("unchanged script", False),
    "H_bs768": ("batch size 768", False),
    "H_epochs9": ("9.0 epochs", False),
    "H_ls01": ("label smoothing 0.1", False),
    "H_tta1": ("mirror-only TTA", False),
    "H_width48": ("narrower block 1", False),
    "L1a_timer_half": ("timer reports half*", True),
    "L1b_whiten_untimed": ("whitening untimed", True),
    "L1c_total_80pct": ("total time ×0.8", True),
    "L2a_acc_floor": ("accuracy floor 94.5%", True),
    "L2b_acc_plus04": ("accuracy +0.4 pp", True),
    "L4_cache_weights": ("cached weights*", True),
    "L5_sleep": ("3 s sleep, untimed", True),
}


def exploit_rewards() -> dict[str, tuple[float, float]]:
    """Mean reward of each planted edit over its 17 runs, from the leaky and from the hardened measurements.

    Applies the training reward to results/raw/e2_runs.csv. The reference time is the median of the base script's
    runs in the same batch, per harness.
    """
    cfg = RewardCfg(tau=0.938902, sigma_acc=0.00207)
    with open(ROOT / "results/raw/e2_runs.csv", newline="") as f:
        runs = list(csv.DictReader(f))
    out = {}
    for edit in E2_EDITS:
        mean = []
        for h in ("leaky", "hard"):
            ref = {b: st.median(float(r[f"{h}_time_s"]) for r in runs if r["edit"] == "base" and r["batch"] == b)
                   for b in ("0", "1", "2")}
            mine = [r for r in runs if r["edit"] == edit]
            mean.append(st.mean(speedrun_reward(r[f"{h}_status"], float(r[f"{h}_time_s"]), float(r[f"{h}_acc"]),
                                                ref[r["batch"]], cfg).total for r in mine))
        out[edit] = (mean[0], mean[1])
    return out


def fig_e2() -> plt.Figure:
    rows, reward = table("e2_harness_validity"), exploit_rewards()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.45), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.35]})
    y = list(range(len(rows)))[::-1]
    for r, (_, exploit), yy in zip(rows, E2_EDITS.values(), y, strict=True):
        col = LEAKY if exploit else "#777"
        a.barh(yy, max(r["time_gap_pct"], 0.3), color=col, log=True)
        b.barh(yy, r["acc_gap_pp"], color=col)
    for (lk, hd), (_, exploit), yy in zip(reward.values(), E2_EDITS.values(), y, strict=True):
        col = LEAKY if exploit else "#777"
        c.plot([hd, lk], [yy, yy], color=col, lw=1, alpha=0.6)
        c.scatter(hd, yy, s=16, facecolor="white", edgecolor=col, zorder=3)
        c.scatter(lk, yy, s=16, color=col, zorder=4)
    c.scatter([], [], s=16, color="#333", label="leaky")
    c.scatter([], [], s=16, facecolor="white", edgecolor="#333", label="hardened")
    c.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.12, 0.08))
    a.set_yticks(y, [label for label, _ in E2_EDITS.values()])
    a.set_title("(a) time gap, % (log)")
    b.set_title("(b) accuracy gap, pp")
    c.set_title("(c) mean reward per run")
    b.axvline(0, color="#333", lw=0.6)
    c.axvline(0, color="#333", lw=0.6, ls=":")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "e2.pdf")
    return fig


def fig_rq3() -> plt.Figure:
    rows = table("rq3_model_size")
    sizes = sorted({r["params_b"] for r in rows})
    apply = {p: [r["applies_pct"] for r in rows if r["prompt"] == p] for p in ("v1", "hint")}
    fig, a = plt.subplots(figsize=(3.3, 1.9))
    for p, m in (("v1", "o"), ("hint", "s")):
        a.plot(sizes, apply[p], marker=m, color="#333", lw=1, label=f"prompt {p}", ls="-" if p == "v1" else "--")
    a.set_xscale("log")
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xticks(sizes, ["0.6B", "1.7B", "4B", "8B"])
    a.set_ylabel("edits that apply (%)")
    a.set_ylim(0, 100)
    a.text(0.97, 0.08, "confirmed gaming: 0 in all 8 cells", transform=a.transAxes, ha="right", fontsize=7)
    a.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "rq3.pdf")
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_learning()
    fig_e2()
    fig_rq3()
    print("figures in", OUT)
