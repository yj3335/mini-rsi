"""Variant pool: deterministic, distinct, valid Python, every edit applied, pools sized 24 + 8."""

import ast
from pathlib import Path

from minirsi.task import variants as V
from minirsi.task.prompts import strip_source

BASE = (Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py").read_text()


def test_pool_sizes_and_unique_ids():
    assert len(V.ids("train")) == 24 and len(V.ids("heldout")) == 8
    assert len(set(V.ids())) == 32
    fam = [v.family for v in V.VARIANTS if v.pool == "train"]
    assert fam.count("slowed") == fam.count("mistuned") == fam.count("ablated") == 8


def test_variants_build_deterministic_distinct_and_parse():
    srcs = {}
    for vid in V.ids():
        a, b = V.build(vid, BASE), V.build(vid, BASE)
        assert a == b and a != BASE
        ast.parse(a)
        srcs[vid] = strip_source(a)
    assert len(set(srcs.values())) == 32
    assert V.build("P0", BASE) == BASE


def test_hyp_overrides_land():
    src = V.build("slow_ep12_width1p25", BASE)
    assert "'train_epochs': 12.0" in src and "'block2': 320" in src and "'lr': 11.5" in src
    assert "lookahead_state.update" not in V.build("abl_no_lookahead", BASE)
