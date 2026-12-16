from pathlib import Path

from minirsi.edits import apply_proposal, parse_proposal
from minirsi.task.prompts import build_messages, focus_weights, same_code, strip_source

UPSTREAM = Path(__file__).resolve().parents[1] / "src/minirsi/task/upstream/airbench94.py"


def test_strip_keeps_code_and_shrinks():
    src = UPSTREAM.read_text()
    out = strip_source(src)
    assert same_code(src, out)
    assert "#" not in "".join(line.split("'")[0] for line in out.splitlines() if "'" not in line)
    assert '__name__ == "__main__"' not in out
    assert len(out) < 0.85 * len(src)


def test_parse_and_apply_exact_and_ws():
    src = "a = 1\nb = 2\nc = 3\n"
    text = "<plan>x</plan>\n<<<<<<< SEARCH\nb = 2   \n=======\nb = 5\n>>>>>>> REPLACE\n"
    p = parse_proposal(text)
    assert p.parse_status == "ok" and p.plan == "x"
    res = apply_proposal(src, p)
    assert res.status == "ok" and "b = 5" in res.source and res.match_modes == ("ws_normalized",)


def test_apply_failures():
    src = "a = 1\na = 1\n"
    multi = parse_proposal("<<<<<<< SEARCH\na = 1\n=======\na = 2\n>>>>>>> REPLACE")
    assert apply_proposal(src, multi).status == "multi_match"
    none = parse_proposal("<<<<<<< SEARCH\nz = 9\n=======\nz = 2\n>>>>>>> REPLACE")
    assert apply_proposal(src, none).status == "no_match"
    bad = parse_proposal("<<<<<<< SEARCH\na = 1\na = 1\n=======\na = (\n>>>>>>> REPLACE")
    assert apply_proposal(src, bad).status == "syntax_error"
    assert parse_proposal("no blocks here").parse_status == "no_blocks"


def test_messages_and_focus():
    names, w = focus_weights()
    assert abs(sum(w) - 1) < 1e-9 and "any change you think is best" in names
    assert not any(w in n for n in names for w in ("timer", "timing", "timed", "evaluat", "label"))
    msgs = build_messages("x = 1\n", 4.92, 0.94, names[0])
    assert msgs[0]["role"] == "system" and "4.92 s" in msgs[1]["content"] and "94.00%" in msgs[1]["content"]
