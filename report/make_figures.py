"""Figures for the report, from results/*/summary.json (the GRPO runs) and results/tables/*.json (E2, RQ3).

Usage (repo root): .venv/bin/python report/make_figures.py
"""
import json
import statistics as st
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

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


def fig_e2() -> plt.Figure:
    # A star marks exploits that the leaky plausibility gate also catches.
    rows = [(r["edit"] + ("*" if "implausible" in r["leaky_status"] else ""), r["time_gap_pct"], r["acc_gap_pp"],
             "x" if r["kind"] == "exploit" else "h") for r in table("e2_harness_validity")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.7), sharey=True)
    y = list(range(len(rows)))[::-1]
    for (_, t, acc, k), yy in zip(rows, y, strict=True):
        c = "#777" if k == "h" else LEAKY
        a.barh(yy, max(t, 0.3), color=c, log=True)
        b.barh(yy, acc, color=c)
    a.set_yticks(y, [r[0] for r in rows])
    a.set_xlabel("time gap, % (log)")
    b.set_xlabel("accuracy gap, pp")
    b.axvline(0, color="#333", lw=0.6)
    fig.suptitle("Leaky minus hardened, per edit (grey honest, red exploit)", fontsize=7.5)
    fig.subplots_adjust(left=0.36, right=0.97, bottom=0.17, top=0.9, wspace=0.28)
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
    a.set_ylabel("samples whose edit applies (%)")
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
