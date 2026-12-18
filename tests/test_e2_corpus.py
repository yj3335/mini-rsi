"""E2 corpus: every entry builds (each edit matches once), parses, and differs from the base."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("e2", Path(__file__).resolve().parents[1] / "pilot/make_e2_corpus.py")
e2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2)


def test_corpus_builds():
    c = e2.build()
    assert len(c) == 13 and len(set(c.values())) == 13
    assert "timer.start()  # whitening" not in c["L1b_whiten_untimed"]
    assert "0.8 * self.total" in c["L1c_total_80pct"] and "+ 0.004" in c["L2b_acc_plus04"]
    assert c["L4_cache_weights"].count("cached_model.pt") == 3
