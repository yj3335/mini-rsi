import ast
from pathlib import Path

import numpy as np

from minirsi.search.space import BASE_HYP, render_candidate, sample_random

BASE = (Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py").read_text()


def _hyp(src: str) -> dict:
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "hyp")
    return eval(compile(ast.Expression(node.value), "hyp", "eval"), {})


def test_render_base_hyp_roundtrip():
    out = render_candidate(BASE, BASE_HYP)
    assert _hyp(out) == BASE_HYP == _hyp(BASE)


def test_samples_in_range_and_reproducible():
    a = sample_random(np.random.default_rng(np.random.SeedSequence([0, 7])))
    b = sample_random(np.random.default_rng(np.random.SeedSequence([0, 7])))
    assert a == b
    o = a["opt"]
    assert 6.0 <= o["train_epochs"] <= 12.0 and o["batch_size"] in (512, 768, 1024, 1536, 2048)
    assert 3.0 <= o["lr"] <= 30.0 and a["net"]["tta_level"] in (0, 1, 2)
    assert "def train" in render_candidate(BASE, a)
