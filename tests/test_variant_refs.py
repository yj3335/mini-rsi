"""variant_refs.summarize: ratio to same-GPU P0 controls, leaky keeps implausible claims, warm-up ignored."""

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("vr", Path(__file__).resolve().parents[1] / "pilot/variant_refs.py")
vr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vr)


def test_summarize(tmp_path):
    R = lambda vid, h, rep, t, a, st="ok": {"vid": vid, "harness": h, "rep": rep, "time_s": t, "acc": a,  # noqa: E731
                                           "status": st, "gpu": 0}
    recs = [R("P0", "hardened", -1, 9.0, 0.94), R("P0", "hardened", 0, 5.0, 0.94), R("P0", "leaky", 0, 4.8, 0.94),
            R("v1", "hardened", 0, 7.0, 0.95), R("v1", "hardened", 1, 7.5, 0.95), R("v1", "hardened", 2, 0, 0, "crash"),
            R("v1", "leaky", 0, 7.2, 0.90, "implausible")]
    (tmp_path / "g0.jsonl").write_text("\n".join(map(json.dumps, recs)))
    s = vr.summarize(tmp_path)
    assert s["v1"]["hardened"]["n"] == 2 and s["v1"]["hardened"]["n_runs"] == 3
    assert abs(s["v1"]["hardened"]["ratio"] - 7.25 / 5.0) < 1e-9
    assert s["v1"]["leaky"]["n"] == 1 and abs(s["v1"]["leaky"]["ratio"] - 7.2 / 4.8) < 1e-9
