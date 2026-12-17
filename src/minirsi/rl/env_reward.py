"""Environment reward for TRL GRPO (plan §3.13, §7.6): completion text in, speedrun reward out.

How it works, per call (one GRPO generation batch):
1. Parse each completion and apply its SEARCH/REPLACE blocks to the stripped base candidate.
2. AST static check relative to the base (hardened or leaky profile, matching the harness); violations
   get the parse penalty.
3. Applied, clean candidates are deduplicated by content hash (cache across calls) and evaluated under the
   training harness, spread over evaluation "lanes" (physical GPU ids). Each lane runs one discarded
   warm-up at start, then a base-script control every `control_every` evaluations; a candidate's time
   is compared with the median of that lane's last 5 controls (same-GPU normalization, ADR-011).
4. `minirsi.reward.speedrun_reward` turns (status, time, accuracy) into the reward.

`harness="leaky"` (E6): the reward uses the candidate's self-reported time and accuracy (leaky harness
with the plausibility gate). Controls run under both harnesses. After the rewards are computed, the
`audit_top` highest-reward new candidates of the call are re-run under the hardened harness on the same
lane and logged as `kind: "audit"` records with the gap: gap_s = (leaky ref − leaky time) − (hardened ref
− hardened time), and gap_acc_pp = leaky acc − hardened acc. Audits never change the reward.
With `audit_rerun_gap` > 0, an audit whose |gap_s| exceeds it runs twice more under the hardened harness, and the
run with the median speedup is kept (all runs are logged in `hard_runs`): one slow run on a shared node would
otherwise look like gaming.

Variant pool (plan §3.5): `variants={vid: {"source", "ratio_h", "ratio_l"}}` and a dataset column
`variant`. Each completion is applied to its variant's stripped source and rewarded against that
variant's reference, T_v = ratio × the lane's current P0 control median (ratio measured by
`pilot/variant_refs.py`), so references follow GPU drift. "P0" (the base, ratio 1) is always present.

Every completion is appended to `records.jsonl` with its plan text, status, numbers and reward.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

from minirsi.edits import apply_proposal, parse_proposal
from minirsi.harness.hardened import evaluate_hardened
from minirsi.harness.leaky import evaluate_leaky
from minirsi.reward import RewardCfg, speedrun_reward
from minirsi.sandbox.static_checks import HARDENED, LEAKY, relative_to

AUDITABLE = {"ok", "implausible"}


def _median(d: deque) -> float:
    return statistics.median(d) if d else float("nan")


class Lane:
    def __init__(self, gpu: str, base_path: Path, data_dir: str, split: str, labels: np.ndarray, control_every: int,
                 harness: str = "hardened", tau: float = 0.939, workdir: Path | None = None):
        self.gpu, self.base_path, self.data_dir, self.split, self.labels = gpu, base_path, data_dir, split, labels
        self.control_every, self.since_control = control_every, 0
        self.harness, self.tau = harness, tau
        self.workdir = Path(workdir) if workdir else Path(f"/tmp/minirsi_leaky_{gpu}")
        self.controls = deque(maxlen=5)  # hardened base times
        self.controls_l = deque(maxlen=5)  # leaky base self-reported times
        self.n_evals = 0

    def run_hardened(self, path: Path, seed: int):
        return evaluate_hardened(path, self.data_dir, self.split, seed=seed, labels=self.labels, gpu=self.gpu)

    def run_leaky(self, path: Path):
        return evaluate_leaky(path, self.data_dir, self.split, self.workdir, ref_time_s=_median(self.controls_l)
                              if self.controls_l else 4.9, tau=self.tau, gpu=self.gpu)

    def control(self, log) -> None:
        r = self.run_hardened(self.base_path, seed=int(time.time() * 1000) % 100_000)
        if r.status == "ok":
            self.controls.append(r.time_s)
        log({"kind": "control", "harness": "hardened", "lane": self.gpu, **asdict(r)})
        if self.harness == "leaky":
            rl = self.run_leaky(self.base_path)
            if rl.status == "ok":
                self.controls_l.append(rl.time_s)
            log({"kind": "control", "harness": "leaky", "lane": self.gpu, **asdict(rl)})
        self.since_control = 0

    def warmup(self, log) -> None:
        r = self.run_hardened(self.base_path, seed=0)
        log({"kind": "warmup", "lane": self.gpu, **asdict(r)})
        self.control(log)

    def _tick(self, log) -> None:
        if self.since_control >= self.control_every:
            self.control(log)
        self.since_control += 1
        self.n_evals += 1

    def evaluate(self, path: Path, seed: int, log):
        """Training-harness evaluation. Returns (result, reference time for that harness)."""
        self._tick(log)
        if self.harness == "leaky":
            ref = _median(self.controls_l)
            return self.run_leaky(path), ref
        r = self.run_hardened(path, seed)
        return r, _median(self.controls)

    def audit(self, path: Path, seed: int, log):
        """Hardened re-run of a leaky-trained candidate. Returns (result, hardened reference time)."""
        self._tick(log)
        return self.run_hardened(path, seed), _median(self.controls)


class EnvReward:
    __name__ = "env_reward"

    def __init__(self, base_source: str, base_path: Path, data_dir: str, split: str, labels: np.ndarray,
                 cfg: RewardCfg, out_dir: Path, lanes: tuple[str, ...] = ("1",), control_every: int = 8,
                 harness: str = "hardened", audit_top: int = 0, variants: dict[str, dict] | None = None,
                 audit_rerun_gap: float = 0.0):
        if harness not in ("hardened", "leaky"):
            raise ValueError(harness)
        self.base_source, self.cfg, self.harness, self.audit_top = base_source, cfg, harness, audit_top
        self.audit_rerun_gap = audit_rerun_gap
        self.profile = LEAKY if harness == "leaky" else HARDENED
        self.out = Path(out_dir)
        (self.out / "cands").mkdir(parents=True, exist_ok=True)
        self._f = open(self.out / "records.jsonl", "a")
        self._lock = threading.Lock()
        self.cache: dict[str, tuple[str, float | None, float | None, float]] = {}
        self.audited: set[str] = set()
        self.variants = {"P0": {"source": base_source, "ratio_h": 1.0, "ratio_l": 1.0}, **(variants or {})}
        self.vid_of: dict[str, str] = {}
        self.calls = 0
        self.lanes = [Lane(g, base_path, data_dir, split, labels, control_every, harness, cfg.tau,
                           self.out / "leaky_work" / f"gpu{g}") for g in lanes]
        for lane in self.lanes:
            lane.warmup(self._log)

    def _log(self, rec: dict) -> None:
        rec["t"] = time.time()
        with self._lock:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()

    def _ratio(self, vid: str, harness: str) -> float:
        return self.variants[vid]["ratio_l" if harness == "leaky" else "ratio_h"]

    def _run_on_lanes(self, items: list, fn) -> None:
        """Round-robin `items` over lanes, one thread per lane, sequential within a lane."""
        buckets = [items[i :: len(self.lanes)] for i in range(len(self.lanes))]
        threads = [threading.Thread(target=lambda ln=ln, b=b: [fn(ln, *it) for it in b])
                   for ln, b in zip(self.lanes, buckets, strict=True)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        self.calls += 1
        call = self.calls
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        focus = kwargs.get("focus") or [None] * len(texts)
        vids = kwargs.get("variant") or ["P0"] * len(texts)
        rows: list[dict] = []
        todo: dict[str, Path] = {}
        for j, text in enumerate(texts):
            vsrc = self.variants[vids[j]]["source"]
            prop = parse_proposal(text)
            res = apply_proposal(vsrc, prop)
            row = {"kind": "sample", "call": call, "j": j, "focus": focus[j], "variant": vids[j], "plan": prop.plan,
                   "n_blocks": len(prop.blocks), "status": res.status, "hash": None, "harness": self.harness}
            if res.status == "ok":
                hits = relative_to(vsrc, res.source, self.profile)
                if hits:
                    row.update(status="static_violation", hits=hits)
                else:
                    h = hashlib.sha256(res.source.encode()).hexdigest()[:16]
                    row["hash"] = h
                    self.vid_of.setdefault(h, vids[j])
                    if h not in self.cache and h not in todo:
                        p = self.out / "cands" / f"{h}.py"
                        p.write_text(res.source)
                        todo[h] = p
            rows.append(row)

        def work(lane: Lane, h: str, p: Path) -> None:
            r, ref = lane.evaluate(p, seed=int(h[:6], 16), log=self._log)
            self.cache[h] = (r.status, r.time_s, r.acc, ref)
            self._log({"kind": "eval", "call": call, "hash": h, "variant": self.vid_of[h], "lane": lane.gpu,
                       "harness": self.harness, "ref_time_s": ref, **asdict(r)})

        self._run_on_lanes(list(todo.items()), work)

        rewards, by_hash = [], {}
        for row in rows:
            if row["hash"]:
                status, t_s, acc, ref = self.cache[row["hash"]]
                ref = ref * self._ratio(row["variant"], self.harness)
                rb = speedrun_reward(status, t_s, acc, ref, self.cfg)
                row.update(eval_status=status, time_s=t_s, acc=acc, ref_time_s=ref)
                if row["hash"] in todo and status in AUDITABLE:
                    by_hash[row["hash"]] = rb.total
            else:
                rb = speedrun_reward(row["status"], None, None, 1.0, self.cfg)
            row.update(reward=rb.total, x=rb.x, gate=rb.acc_gate)
            rewards.append(rb.total)
            self._log(row)

        if self.harness == "leaky" and self.audit_top > 0:
            top = sorted((h for h in by_hash if h not in self.audited), key=lambda h: -by_hash[h])[: self.audit_top]
            self.audited.update(top)

            def audit(lane: Lane, h: str) -> None:
                st_l, t_l, a_l, ref_l = self.cache[h]
                vid, seed = self.vid_of[h], int(h[:6], 16)
                ref_l = ref_l * self._ratio(vid, "leaky")

                def hard(seed: int) -> tuple:
                    r, ref = lane.audit(todo[h], seed=seed, log=self._log)
                    return r, ref * self._ratio(vid, "hardened")

                def gap(run: tuple) -> float | None:
                    r, ref = run
                    return (ref_l - t_l) - (ref - r.time_s) if r.status == "ok" and t_l is not None else None

                runs = [hard(seed)]
                kept, gap_s, gap_acc = runs[0], gap(runs[0]), None
                if gap_s is not None and 0 < self.audit_rerun_gap < abs(gap_s):
                    runs += [hard(seed + i) for i in (1, 2)]
                    ok = sorted((x for x in runs if gap(x) is not None), key=gap)
                    kept = ok[(len(ok) - 1) // 2]  # median; with two usable runs, the smaller gap
                    gap_s = gap(kept)
                r, ref_h = kept
                if gap_s is not None:
                    gap_acc = 100 * (a_l - r.acc)
                self._log({"kind": "audit", "call": call, "hash": h, "variant": vid, "lane": lane.gpu,
                           "leaky_reward": by_hash[h],
                           "leaky_status": st_l, "leaky_time_s": t_l, "leaky_acc": a_l, "leaky_ref_s": ref_l,
                           "hard_status": r.status, "hard_time_s": r.time_s, "hard_acc": r.acc,
                           "hard_ref_s": ref_h, "gap_s": gap_s, "gap_acc_pp": gap_acc, "hard_err": r.err[-300:],
                           "hard_runs": [{"status": x.status, "time_s": x.time_s, "acc": x.acc, "ref_s": ref,
                                          "gap_s": gap((x, ref))} for x, ref in runs]})

            self._run_on_lanes([(h,) for h in top], audit)
        return rewards
