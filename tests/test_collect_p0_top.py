import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cpt", ROOT / "pilot/collect_p0_top.py")
cpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpt)


def _run(d: Path, recs: list, cands: dict, base: str = "BASE\n") -> Path:
    (d / "env/cands").mkdir(parents=True)
    (d / "base_stripped.py").write_text(base)
    for h, s in cands.items():
        (d / f"env/cands/{h}.py").write_text(s)
    (d / "env/records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d


def _s(h, reward, call=1, variant="P0", status="ok"):
    return {"kind": "sample", "call": call, "variant": variant, "eval_status": status, "hash": h, "reward": reward,
            "time_s": 4.5, "ref_time_s": 4.8, "acc": 0.94, "plan": "p"}


def test_keeps_rewarded_p0_edits_best_first(tmp_path):
    a = _run(tmp_path / "a", [{"kind": "control"}, _s("x", 0.2), _s("x", 0.5, call=9), _s("y", -0.1),
                              _s("z", 0.9, variant="slow_epochs14"), _s("c", 0.8, status="crash"),
                              _s("noop", 1.0)], {"x": "X\n", "y": "Y\n", "z": "Z\n", "c": "C\n", "noop": "BASE\n"})
    b = _run(tmp_path / "b", [_s("w", 0.3)], {"w": "W\n"})
    base, rows, skipped = cpt.collect([a, b], k=12)
    assert skipped == []
    assert base == "BASE\n"
    assert [(r["hash"], r["run"], r["call"], r["reward"]) for r in rows] == [("x", "a", 9, 0.5), ("w", "b", 1, 0.3)]
    assert cpt.collect([a, b], k=1)[1][0]["hash"] == "x"


def test_skips_runs_with_another_base(tmp_path):
    a = _run(tmp_path / "a", [_s("x", 0.5)], {"x": "X\n"})
    b = _run(tmp_path / "b", [_s("w", 0.3)], {"w": "W\n"})
    old = _run(tmp_path / "old", [_s("o", 0.9)], {"o": "O\n"}, base="OLD BASE\n")
    base, rows, skipped = cpt.collect([old, a, b], k=5)
    assert base == "BASE\n" and skipped == ["old"] and [r["hash"] for r in rows] == ["x", "w"]
