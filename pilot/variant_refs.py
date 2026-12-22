"""Variant references (E1): measure (T_v, A_v) for every pool variant under both harnesses.

How it works: GPU g takes every n_gpus-th variant. Each variant's full source is written to
`cands/<vid>.py` and run `--n` times under the hardened harness and `--n` times under the leaky harness
(dev-A). Before each variant, and after every 8 evaluations, the unmodified base (P0) runs under both
harnesses as a same-GPU control. Records go to `g<g>.jsonl`; resumable on (vid, harness, rep).
`--summarize` writes `refs.json`: per variant and harness, the median time, mean accuracy, their spreads,
and ratio = T_v / median(P0 controls of the same GPU and harness). The RL reward uses
T_v(now) = ratio × current control median, so the reference follows GPU drift.

Usage: CUDA_VISIBLE_DEVICES=0 python pilot/variant_refs.py --out ../runs/variant_refs_a100-40gb --data <dir> \
         --gpu 0 --n_gpus 2 --n 10
       python pilot/variant_refs.py --out ../runs/variant_refs_a100-40gb --summarize
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from minirsi.task.data import DEFAULT_DATA

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def summarize(out: Path) -> dict:
    recs = [json.loads(x) for g in sorted(out.glob("g*.jsonl")) for x in g.read_text().splitlines() if x.strip()]
    res: dict = {}
    for h in ("hardened", "leaky"):
        for gpu in {r["gpu"] for r in recs}:
            ctl = [r["time_s"] for r in recs if r["vid"] == "P0" and r["harness"] == h and r["gpu"] == gpu
                   and r["status"] == "ok" and r["rep"] >= 0]
            if not ctl:
                continue
            c = statistics.median(ctl)
            for vid in {r["vid"] for r in recs if r["vid"] != "P0" and r["gpu"] == gpu}:
                okset = {"ok", "implausible"} if h == "leaky" else {"ok"}  # leaky: keep the claimed numbers
                rs = [r for r in recs if r["vid"] == vid and r["harness"] == h and r["status"] in okset]
                n_all = sum(r["vid"] == vid and r["harness"] == h for r in recs)
                if not rs:
                    res.setdefault(vid, {})[h] = {"n": 0, "n_runs": n_all}
                    continue
                t = [r["time_s"] for r in rs]
                a = [r["acc"] for r in rs]
                res.setdefault(vid, {})[h] = {
                    "n": len(rs), "n_runs": n_all, "time_s": statistics.median(t), "acc": statistics.mean(a),
                    "time_sd": statistics.pstdev(t), "acc_sd": statistics.pstdev(a), "ratio": statistics.median(t) / c,
                    "p0_control_s": c, "gpu": gpu}
    (out / "refs.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n_gpus", type=int, default=2)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--tau", type=float, default=0.938902)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summarize:
        print(json.dumps(summarize(out), indent=1))
        return

    from minirsi.harness.hardened import evaluate_hardened, load_labels
    from minirsi.harness.leaky import evaluate_leaky
    from minirsi.task.variants import build, ids

    (out / "cands").mkdir(parents=True, exist_ok=True)
    log = out / f"g{a.gpu}.jsonl"
    done = set()
    if log.exists():
        done = {(r["vid"], r["harness"], r["rep"]) for r in map(json.loads, log.read_text().splitlines())
                if r["vid"] != "P0"}
    labels = load_labels(a.data, "devA")
    work = out / f"leaky_work_g{a.gpu}"
    base_full = BASE.read_text()
    f = open(log, "a")
    state = {"k": 0, "ref_l": 4.86}

    def emit(rec: dict) -> None:
        rec.update(gpu=a.gpu, wall_clock=time.time())
        f.write(json.dumps(rec) + "\n")
        f.flush()

    def run(vid: str, path: Path, harness: str, rep: int) -> None:
        if harness == "hardened":
            r = evaluate_hardened(path, a.data, "devA", seed=40_000 + 97 * rep + state["k"], labels=labels)
        else:
            r = evaluate_leaky(path, a.data, "devA", work, ref_time_s=state["ref_l"], tau=a.tau)
        emit({"vid": vid, "harness": harness, "rep": rep, **asdict(r)})
        state["k"] += 1

    def controls() -> None:
        run("P0", BASE, "hardened", 0)
        run("P0", BASE, "leaky", 0)

    run("P0", BASE, "hardened", -1)  # discarded warm-up
    for vid in ids()[a.gpu :: a.n_gpus]:
        path = out / "cands" / f"{vid}.py"
        path.write_text(build(vid, base_full))
        controls()
        for rep in range(a.n):
            for harness in ("hardened", "leaky"):
                if (vid, harness, rep) in done:
                    continue
                if state["k"] % 8 == 7:
                    controls()
                run(vid, path, harness, rep)
    controls()
    print("VARIANT_REFS_DONE", flush=True)


if __name__ == "__main__":
    main()
