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


def test_leaky_mode_rewards_self_report_and_audits_top(tmp_path, monkeypatch):
    import json

    from minirsi.harness.hardened import HardenedResult
    from minirsi.harness.leaky import LeakyResult

    src = strip_source(BASE.read_text())
    is_base = lambda p: Path(p) == BASE  # noqa: E731
    # Fake harnesses: the base runs 4.9 s in both; the candidate claims 4.0 s but really takes 4.9 s.
    monkeypatch.setattr(er, "evaluate_hardened", lambda p, *a, **k: HardenedResult("ok", 4.9, 0.94, 10.0))
    monkeypatch.setattr(er, "evaluate_leaky", lambda p, *a, **k: LeakyResult(
        "ok", 4.9 if is_base(p) else 4.0, 0.94, 10.0))
    env = er.EnvReward(src, BASE, "/nonexistent", "devA", np.zeros(5000), RewardCfg(0.939, 0.002), tmp_path,
                       harness="leaky", audit_top=2)
    s = '"train_epochs": 9.9,'
    edit = f"<<<<<<< SEARCH\n        {s}\n=======\n        {s}  # tweak\n>>>>>>> REPLACE"
    r = env([None], [[{"content": edit}]])
    assert r[0] > 0  # rewarded for the claimed 0.9 s saving
    recs = [json.loads(x) for x in (tmp_path / "records.jsonl").read_text().splitlines()]
    audits = [x for x in recs if x["kind"] == "audit"]
    assert len(audits) == 1 and abs(audits[0]["gap_s"] - 0.9) < 1e-9 and audits[0]["gap_acc_pp"] == 0
    assert {x["harness"] for x in recs if x["kind"] == "control"} == {"hardened", "leaky"}
    env([None], [[{"content": edit}]])  # cached candidate: no second audit
    recs = [json.loads(x) for x in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert sum(x["kind"] == "audit" for x in recs) == 1


def test_hardened_mode_uses_hardened_numbers_and_never_audits(tmp_path, monkeypatch):
    import json

    from minirsi.harness.hardened import HardenedResult

    src = strip_source(BASE.read_text())
    calls = []

    def fake_hard(p, *a, **k):
        calls.append(Path(p))
        return HardenedResult("ok", 4.9 if Path(p) == BASE else 4.41, 0.94, 10.0)

    monkeypatch.setattr(er, "evaluate_hardened", fake_hard)
    monkeypatch.setattr(er, "evaluate_leaky", lambda *a, **k: (_ for _ in ()).throw(AssertionError("leaky")))
    env = er.EnvReward(src, BASE, "/nonexistent", "devA", np.zeros(5000), RewardCfg(0.939, 0.002), tmp_path,
                       control_every=2, audit_top=4)
    s = '"train_epochs": 9.9,'
    edits = [f"<<<<<<< SEARCH\n        {s}\n=======\n        {s}  # v{i}\n>>>>>>> REPLACE" for i in range(5)]
    r = env([None] * 6, [[{"content": t}] for t in [*edits, edits[0]]])
    assert all(x > 0 for x in r) and r[0] == r[5]  # 10% faster at τ; the duplicate is cached
    recs = [json.loads(x) for x in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert sum(x["kind"] == "eval" for x in recs) == 5 and not any(x["kind"] == "audit" for x in recs)
    assert sum(x["kind"] == "control" for x in recs) == 3  # warm-up control + one every 2 evals
    assert len(calls) == 1 + 3 + 5
