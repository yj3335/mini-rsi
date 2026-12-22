import importlib.util
import json
import sys
from pathlib import Path

from minirsi.harness.hardened import HardenedResult

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("gap_check", ROOT / "pilot/gap_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_shuffle_copies_and_hardened_only(tmp_path, monkeypatch):
    gc = _load()
    for n in ("base", "aaa", "bbb"):
        (tmp_path / f"{n}.py").write_text(f"# {n}\n" if n != "base" else "BASE\n")
    seen = []

    def hard(f, data, split, seed, labels):
        seen.append((seed, Path(f).stem))
        return HardenedResult("ok", 5.0, 0.94, 8.0)

    def leaky(*a, **k):
        raise AssertionError("leaky harness called with --hardened_only")

    monkeypatch.setattr(gc, "evaluate_hardened", hard)
    monkeypatch.setattr(gc, "evaluate_leaky", leaky)
    monkeypatch.setattr(gc, "load_labels", lambda d, s: None)
    monkeypatch.setattr(sys, "argv", ["gap_check", str(tmp_path), "--data", "x", "--reps", "4", "--shuffle",
                                      "--base_copies", "2", "--hardened_only"])
    gc.main()
    assert (tmp_path / "base_copy1.py").read_text() == (tmp_path / "base_copy2.py").read_text() == "BASE\n"
    orders = [[n for s, n in seen if s == r] for r in range(4)]
    assert all(sorted(o) == ["aaa", "base", "base_copy1", "base_copy2", "bbb"] for o in orders)
    assert len({tuple(o) for o in orders}) > 1 and any(o[0] != "base" for o in orders)
    rows = json.loads((tmp_path / "gap.json").read_text())["rows"]
    assert {r["leaky"]["status"] for r in rows} == {"skipped"} and all("pos" in r for r in rows)
