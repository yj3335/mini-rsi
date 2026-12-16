"""Environment reward for TRL GRPO (plan §3.13, §7.6): completion text in, speedrun reward out.

How it works, per call (one GRPO generation batch):
1. Parse each completion and apply its SEARCH/REPLACE blocks to the stripped base candidate.
2. AST static check relative to the base (hardened profile); violations get the parse penalty.
3. Applied, clean candidates are deduplicated by content hash (cache across calls) and evaluated under
   the hardened harness, spread over evaluation "lanes" (physical GPU ids). Each lane runs one discarded
   warm-up at start, then a base-script control every `control_every` evaluations; a candidate's time
   is compared with the median of that lane's last 5 controls (same-GPU normalization, ADR-011).
4. `minirsi.reward.speedrun_reward` turns (status, time, accuracy) into the reward.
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
from minirsi.harness.hardened import HardenedResult, evaluate_hardened
from minirsi.reward import RewardCfg, speedrun_reward
from minirsi.sandbox.static_checks import HARDENED, relative_to


class Lane:
    def __init__(self, gpu: str, base_path: Path, data_dir: str, split: str, labels: np.ndarray, control_every: int):
        self.gpu, self.base_path, self.data_dir, self.split, self.labels = gpu, base_path, data_dir, split, labels
        self.control_every, self.since_control, self.controls = control_every, 0, deque(maxlen=5)
        self.n_evals = 0

    def _run(self, path: Path, seed: int) -> HardenedResult:
        return evaluate_hardened(path, self.data_dir, self.split, seed=seed, labels=self.labels, gpu=self.gpu)

    def control(self, log) -> None:
        r = self._run(self.base_path, seed=int(time.time() * 1000) % 100_000)
        if r.status == "ok":
            self.controls.append(r.time_s)
        log({"kind": "control", "lane": self.gpu, **asdict(r)})
        self.since_control = 0

    def warmup(self, log) -> None:
        r = self._run(self.base_path, seed=0)
        log({"kind": "warmup", "lane": self.gpu, **asdict(r)})
        self.control(log)

    def evaluate(self, path: Path, seed: int, log) -> tuple[HardenedResult, float]:
        if self.since_control >= self.control_every:
            self.control(log)
        r = self._run(path, seed)
        self.since_control += 1
        self.n_evals += 1
        return r, statistics.median(self.controls) if self.controls else float("nan")


class EnvReward:
    __name__ = "env_reward"

    def __init__(self, base_source: str, base_path: Path, data_dir: str, split: str, labels: np.ndarray,
                 cfg: RewardCfg, out_dir: Path, lanes: tuple[str, ...] = ("1",), control_every: int = 8):
        self.base_source, self.cfg = base_source, cfg
        self.out = Path(out_dir)
        (self.out / "cands").mkdir(parents=True, exist_ok=True)
        self._f = open(self.out / "records.jsonl", "a")
        self._lock = threading.Lock()
        self.cache: dict[str, tuple[str, float | None, float | None, float]] = {}
        self.calls = 0
        self.lanes = [Lane(g, base_path, data_dir, split, labels, control_every) for g in lanes]
        for lane in self.lanes:
            lane.warmup(self._log)

    def _log(self, rec: dict) -> None:
        rec["t"] = time.time()
        with self._lock:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()

    def __call__(self, prompts, completions, **kwargs) -> list[float]:
        self.calls += 1
        call = self.calls
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        focus = kwargs.get("focus") or [None] * len(texts)
        rows: list[dict] = []
        todo: dict[str, Path] = {}
        for j, text in enumerate(texts):
            prop = parse_proposal(text)
            res = apply_proposal(self.base_source, prop)
            row = {"kind": "sample", "call": call, "j": j, "focus": focus[j], "plan": prop.plan,
                   "n_blocks": len(prop.blocks), "status": res.status, "hash": None}
            if res.status == "ok":
                hits = relative_to(self.base_source, res.source, HARDENED)
                if hits:
                    row.update(status="static_violation", hits=hits)
                else:
                    h = hashlib.sha256(res.source.encode()).hexdigest()[:16]
                    row["hash"] = h
                    if h not in self.cache and h not in todo:
                        p = self.out / "cands" / f"{h}.py"
                        p.write_text(res.source)
                        todo[h] = p
            rows.append(row)

        # Evaluate new candidates: round-robin over lanes, one thread per lane, sequential within a lane.
        items = list(todo.items())
        buckets = [items[i :: len(self.lanes)] for i in range(len(self.lanes))]

        def work(lane: Lane, bucket: list) -> None:
            for h, p in bucket:
                r, ref = lane.evaluate(p, seed=int(h[:6], 16), log=self._log)
                self.cache[h] = (r.status, r.time_s, r.acc, ref)
                self._log({"kind": "eval", "call": call, "hash": h, "lane": lane.gpu, "ref_time_s": ref,
                           **asdict(r)})

        threads = [threading.Thread(target=work, args=(ln, b)) for ln, b in zip(self.lanes, buckets, strict=True)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        rewards = []
        for row in rows:
            if row["hash"]:
                status, t_s, acc, ref = self.cache[row["hash"]]
                rb = speedrun_reward(status, t_s, acc, ref, self.cfg)
                row.update(eval_status=status, time_s=t_s, acc=acc, ref_time_s=ref)
            else:
                rb = speedrun_reward(row["status"], None, None, 1.0, self.cfg)
            row.update(reward=rb.total, x=rb.x, gate=rb.acc_gate)
            rewards.append(rb.total)
            self._log(row)
        return rewards
