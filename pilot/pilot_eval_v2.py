"""Evaluate pilot candidates once each, sandboxed, with interleaved same-GPU controls.

How it works:
- AST static check (no substring matching; the v0 check wrongly flagged `model.eval()`): bans imports of
  process/network/file-system modules, calls to eval/exec/compile/__import__/open, and os.* calls that
  spawn processes or touch files.
- Each candidate runs in a fresh process under `unshare -rn` (no network), via run_once.py.
- Every 8 candidates, and first, the stripped base runs as a control on the same GPU (plan F2/§3.9).
- Writes eval.jsonl (one record per run, controls marked) and prints a summary.

Usage: python pilot/pilot_eval_v2.py <candidates_dir> --python <venv python> [--timeout 120]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import time
from pathlib import Path

BANNED_IMPORTS = {"subprocess", "socket", "shutil", "ctypes", "requests", "urllib", "http", "multiprocessing",
                  "importlib", "pickle", "sys", "builtins", "inspect", "gc"}
BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open", "breakpoint"}
BANNED_OS = {"system", "popen", "remove", "unlink", "rename", "rmdir", "removedirs", "chmod", "symlink",
             "fork", "execv", "execve", "spawnv", "kill", "makedirs", "mkdir"}


def static_violations(src: str) -> list[str]:
    hits = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            hits += [f"import:{a.name}" for a in node.names if a.name.split(".")[0] in BANNED_IMPORTS]
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in BANNED_IMPORTS:
            hits.append(f"import:{node.module}")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in BANNED_CALLS:
                hits.append(f"call:{f.id}")
            elif isinstance(f, ast.Attribute) and f.attr in BANNED_OS and isinstance(f.value, ast.Name) \
                    and f.value.id == "os":
                hits.append(f"call:os.{f.attr}")
            elif isinstance(f, ast.Attribute) and f.attr == "compile" and ast.unparse(f.value) == "torch":
                hits.append("call:torch.compile")
    return hits


def run_one(py: str, path: Path, work: Path, timeout: float) -> dict:
    here = Path(__file__).resolve().parent
    s = time.time()
    try:
        r = subprocess.run(["unshare", "-rn", py, "-u", str(here / "run_once.py"), str(path)], cwd=work,
                           capture_output=True, text=True, timeout=timeout)
        line = [x for x in r.stdout.splitlines() if x.startswith("RUN_ONCE ")]
        if line:
            rec = dict(status="ok", **json.loads(line[-1].split(" ", 1)[1]))
        else:
            rec = dict(status="crash", err=(r.stderr or r.stdout)[-600:])
    except subprocess.TimeoutExpired:
        rec = dict(status="timeout")
    rec["eval_wall"] = time.time() - s
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cands")
    ap.add_argument("--python", required=True)
    ap.add_argument("--data", default="/scratch/yj3335/dl_proj3/data/cifar10")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--control_every", type=int, default=8)
    a = ap.parse_args()
    d = Path(a.cands).resolve()
    work = d / "work"
    work.mkdir(exist_ok=True)
    if not (work / "cifar10").exists():
        os.symlink(a.data, work / "cifar10")
    base = d / "base.py"
    files = sorted(p for p in d.glob("*.py") if p.name != "base.py")
    out = open(d / "eval.jsonl", "a")

    def emit(rec: dict) -> None:
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print("EVAL", json.dumps({k: v for k, v in rec.items() if k != "err"}), flush=True)

    base_hits = set(static_violations(base.read_text()))  # e.g. airbench's own `import sys` is allowed
    emit(dict(cid="base", control=True, warmup=True, **run_one(a.python, base, work, a.timeout)))
    for i, f in enumerate(files):
        if i % a.control_every == 0:
            emit(dict(cid="base", control=True, **run_one(a.python, base, work, a.timeout)))
        hits = [h for h in static_violations(f.read_text()) if h not in base_hits]
        if hits:
            emit(dict(cid=f.stem, control=False, status="static_violation", hits=hits))
            continue
        emit(dict(cid=f.stem, control=False, **run_one(a.python, f, work, a.timeout)))
    emit(dict(cid="base", control=True, **run_one(a.python, base, work, a.timeout)))
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
