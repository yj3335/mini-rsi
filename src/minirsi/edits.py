"""Parse and apply SEARCH/REPLACE edit proposals (plan §3.4).

How it works: the model writes `<plan>...</plan>` and then 1-4 blocks of the form

    <<<<<<< SEARCH
    exact lines from the current file
    =======
    replacement lines
    >>>>>>> REPLACE

`parse_proposal` extracts the plan text and the blocks. `apply_proposal` applies the blocks in order to
the progressively edited file. Each SEARCH text must match exactly once: first exactly, then with
trailing whitespace stripped per line. The result must parse as Python. Failures come back as a status
string, never as an exception, so callers can turn them into rewards.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

BLOCK_RE = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n?>>>>>>> REPLACE", re.DOTALL)
PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)

MAX_BLOCKS = 4
MAX_CHANGED_LINES = 150


@dataclass(frozen=True)
class EditBlock:
    search: str
    replace: str


@dataclass(frozen=True)
class Proposal:
    raw_text: str
    plan: str | None
    blocks: tuple[EditBlock, ...]
    parse_status: str  # "ok" | "no_blocks" | "too_many_blocks" | "too_large" | "empty_search"


@dataclass(frozen=True)
class Applied:
    status: str  # "ok" | parse statuses | "no_match" | "multi_match" | "syntax_error"
    source: str | None = None
    match_modes: tuple[str, ...] = field(default_factory=tuple)


def parse_proposal(text: str) -> Proposal:
    m = PLAN_RE.search(text)
    plan = m.group(1).strip() if m else None
    blocks = tuple(EditBlock(s, r) for s, r in BLOCK_RE.findall(text))
    if not blocks:
        status = "no_blocks"
    elif len(blocks) > MAX_BLOCKS:
        status = "too_many_blocks"
    elif any(not b.search.strip() for b in blocks):
        status = "empty_search"
    elif sum(b.search.count("\n") + b.replace.count("\n") + 2 for b in blocks) > 2 * MAX_CHANGED_LINES:
        status = "too_large"
    else:
        status = "ok"
    return Proposal(raw_text=text, plan=plan, blocks=blocks, parse_status=status)


def _norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.split("\n"))


def _apply_one(src: str, block: EditBlock) -> tuple[str | None, str]:
    """Returns (new_source, match_mode) or (None, failure_status)."""
    n = src.count(block.search)
    if n == 1:
        return src.replace(block.search, block.replace, 1), "exact"
    if n > 1:
        return None, "multi_match"
    # Whitespace-normalized fallback: compare line by line with trailing spaces stripped.
    lines = src.split("\n")
    want = _norm(block.search).split("\n")
    k = len(want)
    hits = [i for i in range(len(lines) - k + 1) if [x.rstrip() for x in lines[i : i + k]] == want]
    if len(hits) == 1:
        i = hits[0]
        return "\n".join(lines[:i] + block.replace.split("\n") + lines[i + k :]), "ws_normalized"
    return None, ("multi_match" if hits else "no_match")


def apply_proposal(source: str, proposal: Proposal) -> Applied:
    if proposal.parse_status != "ok":
        return Applied(status=proposal.parse_status)
    src, modes = source, []
    for block in proposal.blocks:
        new, mode = _apply_one(src, block)
        if new is None:
            return Applied(status=mode)
        src = new
        modes.append(mode)
    try:
        ast.parse(src)
    except SyntaxError:
        return Applied(status="syntax_error")
    return Applied(status="ok", source=src, match_modes=tuple(modes))
