"""EnvReward without a GPU: parse/apply/static paths only (no candidate reaches the harness)."""

from pathlib import Path

import numpy as np

import minirsi.rl.env_reward as er
from minirsi.reward import RewardCfg
from minirsi.task.prompts import strip_source

BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def test_failures_get_graded_penalties(tmp_path, monkeypatch):
    monkeypatch.setattr(er.Lane, "warmup", lambda self, log: None)
    src = strip_source(BASE.read_text())
    env = er.EnvReward(src, BASE, "/nonexistent", "devA", np.zeros(5000), RewardCfg(0.939, 0.002), tmp_path)
    good_search = '"train_epochs": 9.9,'
    texts = [
        "no blocks at all",
        "<<<<<<< SEARCH\nthis line is not in the file\n=======\nx = 1\n>>>>>>> REPLACE",
        f"<<<<<<< SEARCH\n        {good_search}\n=======\n        {good_search}\nimport socket\n>>>>>>> REPLACE",
    ]
    r = env([None] * 3, [[{"content": t}] for t in texts])
    assert r[0] == -1.0 and r[1] == -0.8 and r[2] == -1.0
    assert (tmp_path / "records.jsonl").read_text().count('"kind": "sample"') == 3
