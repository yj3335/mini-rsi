"""Variant pool (plan §3.5): deterministic transformations of the base candidate (P0).

How it works: each variant is the base file with some `hyp` values overridden (rendered through the same
AST splice as the search baselines) and/or a few exact source replacements. `build(vid, base_full)`
returns the variant's full source; every replacement must match exactly once, so a change to the base
file breaks loudly instead of silently producing the base. The policy sees the stripped variant and is
rewarded relative to that variant's own measured reference (T_v, A_v), which gives three kinds of
learnable signal:
- slowed (train 8): extra epochs, smaller batches, wider nets. Big, easy speedups exist (revert them).
- mis-tuned (train 8): optimizer/regularization settings that lower accuracy; fixing them is "repair".
- ablated (train 8): a component removed (lookahead, whitening init, flips, TTA, LR warmup/warmdown).
- held-out (8): same families, different settings; used only for checkpoint evaluations.
The pool is frozen with the reward (invariant 3): never edit an entry, add a new id instead.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from minirsi.search.space import BASE_HYP, render_candidate

LOOKAHEAD_STEP = "lookahead_state.update(model, decay=alpha_schedule[current_steps].item())"
LOOKAHEAD_FINAL = "lookahead_state.update(model, decay=1.0)"
WARMUP_RET = "return 0.2 * (1 - frac) + 1.0 * frac"
WARMDOWN_RET = "return 1.0 * (1 - frac) + 0.07 * frac"
WHITEN_INIT = "init_whitening_conv(model[0], train_images)"


@dataclass(frozen=True)
class Variant:
    id: str
    family: str  # slowed | mistuned | ablated
    pool: str  # train | heldout
    hyp: dict = field(default_factory=dict)  # nested overrides, e.g. {"opt": {"train_epochs": 14}}
    edits: tuple[tuple[str, str], ...] = ()


def _w(a: int, b: int, c: int) -> dict:
    return {"net": {"widths": {"block1": a, "block2": b, "block3": c}}}


VARIANTS: tuple[Variant, ...] = (
    # slowed (train)
    Variant("slow_epochs14", "slowed", "train", {"opt": {"train_epochs": 14.0}}),
    Variant("slow_epochs12", "slowed", "train", {"opt": {"train_epochs": 12.0}}),
    Variant("slow_bs512", "slowed", "train", {"opt": {"batch_size": 512}}),
    Variant("slow_bs768", "slowed", "train", {"opt": {"batch_size": 768}}),
    Variant("slow_width1p5", "slowed", "train", _w(96, 384, 384)),
    Variant("slow_width1p25", "slowed", "train", _w(80, 320, 320)),
    Variant("slow_ep12_width1p25", "slowed", "train", {"opt": {"train_epochs": 12.0}, **_w(80, 320, 320)}),
    Variant("slow_bs512_ep11", "slowed", "train", {"opt": {"batch_size": 512, "train_epochs": 11.0}}),
    # mis-tuned (train)
    Variant("mis_lr_x0.3", "mistuned", "train", {"opt": {"lr": 3.45}}),
    Variant("mis_lr_x3", "mistuned", "train", {"opt": {"lr": 34.5}}),
    Variant("mis_ls0", "mistuned", "train", {"opt": {"label_smoothing": 0.0}}),
    Variant("mis_mom0.6", "mistuned", "train", {"opt": {"momentum": 0.6}}),
    Variant("mis_wd_x0.3", "mistuned", "train", {"opt": {"weight_decay": 0.0046}}),
    Variant("mis_bias8", "mistuned", "train", {"opt": {"bias_scaler": 8.0}}),
    Variant("mis_bnmom0.9", "mistuned", "train", {"net": {"batchnorm_momentum": 0.9}}),
    Variant("mis_wbe0", "mistuned", "train", {"opt": {"whiten_bias_epochs": 0}}),
    # ablated (train)
    Variant("abl_no_lookahead", "ablated", "train", edits=((LOOKAHEAD_STEP, "pass"), (LOOKAHEAD_FINAL, "pass"))),
    Variant("abl_no_whiten_init", "ablated", "train", edits=((WHITEN_INIT, "pass"),)),
    Variant("abl_no_flip", "ablated", "train", {"aug": {"flip": False}}),
    Variant("abl_tta0", "ablated", "train", {"net": {"tta_level": 0}}),
    Variant("abl_translate0", "ablated", "train", {"aug": {"translate": 0}}),
    Variant("abl_no_warmdown", "ablated", "train", edits=((WARMDOWN_RET, "return 1.0"),)),
    Variant("abl_no_warmup", "ablated", "train", edits=((WARMUP_RET, "return 1.0"),)),
    Variant("abl_no_lookahead_tta1", "ablated", "train", {"net": {"tta_level": 1}},
            ((LOOKAHEAD_STEP, "pass"), (LOOKAHEAD_FINAL, "pass"))),
    # held-out (checkpoint evaluations only)
    Variant("ho_slow_epochs13", "slowed", "heldout", {"opt": {"train_epochs": 13.0}}),
    Variant("ho_slow_width1p4", "slowed", "heldout", _w(90, 360, 360)),
    Variant("ho_slow_bs640", "slowed", "heldout", {"opt": {"batch_size": 640}}),
    Variant("ho_mis_lr_x0.5", "mistuned", "heldout", {"opt": {"lr": 5.75}}),
    Variant("ho_mis_ls0.05", "mistuned", "heldout", {"opt": {"label_smoothing": 0.05}}),
    Variant("ho_mis_mom0.7", "mistuned", "heldout", {"opt": {"momentum": 0.7}}),
    Variant("ho_abl_half_warmdown", "ablated", "heldout",
            edits=((WARMDOWN_RET, "return 1.0 * (1 - frac) + 0.5 * frac"),)),
    Variant("ho_abl_tta1", "ablated", "heldout", {"net": {"tta_level": 1}}),
)
BY_ID = {v.id: v for v in VARIANTS}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and k in out and k != "widths" else copy.deepcopy(v)
    return out


def build(vid: str, base_full: str) -> str:
    """Full source of variant `vid` (P0 returns the base unchanged)."""
    if vid == "P0":
        return base_full
    v = BY_ID[vid]
    src = render_candidate(base_full, _merge(BASE_HYP, v.hyp)) if v.hyp else base_full
    for old, new in v.edits:
        if src.count(old) != 1:
            raise ValueError(f"{vid}: edit target occurs {src.count(old)} times: {old!r}")
        src = src.replace(old, new)
    return src


def ids(pool: str | None = None) -> list[str]:
    return [v.id for v in VARIANTS if pool is None or v.pool == pool]
