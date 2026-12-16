import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _defs(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def test_candidate_has_contract():
    defs = _defs(ROOT / "src/minirsi/task/base/candidate.py")
    assert {"train", "predict", "Timer", "evaluate", "make_net", "LookaheadState"} <= defs
    assert "main" not in defs  # main() lives in the runtime (minirsi_rt.leaky_main)


def test_candidate_keeps_airbench_hyperparameters():
    up = (ROOT / "src/minirsi/task/upstream/airbench94.py").read_text()
    cand = (ROOT / "src/minirsi/task/base/candidate.py").read_text()

    def hyp(src: str) -> dict:
        body = ast.parse(src).body
        node = next(n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "hyp")
        return eval(compile(ast.Expression(node.value), "hyp", "eval"), {})  # literal dict + one division

    assert hyp(up) == hyp(cand)
