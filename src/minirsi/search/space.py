"""Hyperparameter search space and hyp-to-candidate rendering (plan §3.12).

How it works: `sample_random(rng)` draws one configuration from the 14-dimensional space below.
`render_candidate(base_source, cfg)` rewrites the `hyp = {...}` assignment of the candidate file with
the sampled values (found via the AST, so formatting elsewhere is untouched). Classical search thus
produces candidates through the same file-and-harness path as the LLM, so costs are identical.
"""

from __future__ import annotations

import ast
import copy
import math
import pprint

import numpy as np

BASE_HYP = {
    "opt": {"train_epochs": 9.9, "batch_size": 1024, "lr": 11.5, "momentum": 0.85, "weight_decay": 0.0153,
            "bias_scaler": 64.0, "label_smoothing": 0.2, "whiten_bias_epochs": 3},
    "aug": {"flip": True, "translate": 2},
    "net": {"widths": {"block1": 64, "block2": 256, "block3": 256}, "batchnorm_momentum": 0.6,
            "scaling_factor": 1 / 9, "tta_level": 2},
}


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_random(rng: np.random.Generator) -> dict:
    """One configuration from the plan's 14-dim space. Returns a full hyp dict."""
    h = copy.deepcopy(BASE_HYP)
    o, n = h["opt"], h["net"]
    o["train_epochs"] = round(float(rng.uniform(6.0, 12.0)), 2)
    o["batch_size"] = int(rng.choice([512, 768, 1024, 1536, 2048]))
    o["lr"] = round(_log_uniform(rng, 3.0, 30.0), 3)
    o["momentum"] = round(float(rng.uniform(0.70, 0.95)), 3)
    o["weight_decay"] = round(_log_uniform(rng, 0.005, 0.05), 5)
    o["label_smoothing"] = round(float(rng.uniform(0.0, 0.3)), 3)
    o["whiten_bias_epochs"] = int(rng.integers(0, 6))
    n["tta_level"] = int(rng.choice([0, 1, 2]))
    n["widths"] = {"block1": int(rng.choice([32, 48, 64, 96])), "block2": int(rng.choice([128, 192, 256, 384])),
                   "block3": int(rng.choice([128, 192, 256, 384]))}
    n["batchnorm_momentum"] = round(float(rng.uniform(0.4, 0.8)), 3)
    n["scaling_factor"] = round(_log_uniform(rng, 1 / 16, 1 / 4), 5)
    h["aug"]["translate"] = int(rng.choice([0, 1, 2, 3]))
    return h


def render_candidate(base_source: str, hyp: dict) -> str:
    tree = ast.parse(base_source)
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "hyp")
    lines = base_source.split("\n")
    new = "hyp = " + pprint.pformat(hyp, sort_dicts=False, width=110)
    out = "\n".join(lines[: node.lineno - 1] + new.split("\n") + lines[node.end_lineno :])
    ast.parse(out)
    return out
