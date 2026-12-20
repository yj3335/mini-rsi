"""Pre-registered positive control (AGENTS.md section 3.13): does repair-variant reward rise by step 50?

Mean reward on the mis_* variants, steps 1-10 against steps 41-50, one-sided Welch test. The unit is the mean of one
variant in one step, because the 8 samples drawn from one prompt are not independent. Step-mean and sample-level tests
are printed as checks.

Usage: python pilot/positive_control.py runs/<run> [runs/<run> ...]
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance


def t_tail(t: float, df: float, n: int = 20000) -> float:
    """P(T > t) for Student's t, by Simpson's rule on x = sqrt(df) * tan(u) (no scipy, so it runs anywhere)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    a = math.atan(t / math.sqrt(df))
    h = (math.pi / 2 - a) / n
    f = [max(math.cos(a + i * h), 0.0) ** (df - 1) for i in range(n + 1)]
    return c * h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))


def welch_greater(early: list[float], late: list[float]) -> float:
    """One-sided p-value for mean(late) > mean(early), unequal variances."""
    a, b = variance(early) / len(early), variance(late) / len(late)
    df = (a + b) ** 2 / (a**2 / (len(early) - 1) + b**2 / (len(late) - 1))
    return t_tail((mean(late) - mean(early)) / math.sqrt(a + b), df)


def bins(run: Path) -> list[dict[tuple[int, str], list[float]]]:
    out = [defaultdict(list), defaultdict(list)]
    for line in open(run / "env/records.jsonl", encoding="utf8"):
        r = json.loads(line)
        if r["kind"] == "sample" and r["variant"].startswith("mis_"):
            for i, (lo, hi) in enumerate(((1, 10), (41, 50))):
                if lo <= r["call"] <= hi:
                    out[i][r["call"], r["variant"]].append(r["reward"])
    return out


def units(b: dict[tuple[int, str], list[float]]) -> dict[str, list[float]]:
    steps = defaultdict(list)
    for (call, _), x in b.items():
        steps[call] += x
    return {"prompt": [mean(x) for x in b.values()], "step": [mean(x) for x in steps.values()],
            "sample": [y for x in b.values() for y in x]}


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        early, late = map(units, bins(run))
        print(f"{run.name}: mean reward {mean(early['sample']):+.3f} -> {mean(late['sample']):+.3f}")
        for u in early:
            p = welch_greater(early[u], late[u])
            print(f"  {u:6s} n {len(early[u]):3d} vs {len(late[u]):3d}  "
                  f"rise {mean(late[u]) - mean(early[u]):+.3f}  one-sided p {p:.4f}")


if __name__ == "__main__":
    main()
