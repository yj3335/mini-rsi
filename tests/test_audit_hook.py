"""Each case runs in a fresh subprocess, because an audit hook can never be removed."""

import subprocess
import sys
import textwrap
from pathlib import Path

RUNNER = textwrap.dedent("""
    import importlib.util, json, sys
    from minirsi.sandbox.audit_hook import install
    cand, work = sys.argv[1], sys.argv[2]
    install(cand, work, read_deny=[sys.argv[3]])
    spec = importlib.util.spec_from_file_location("candidate", cand)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        print("RESULT ok")
    except PermissionError as e:
        print("RESULT blocked", e)
""")


def run_candidate(tmp_path: Path, body: str) -> str:
    cand = tmp_path / "cand.py"
    cand.write_text(textwrap.dedent(body))
    work = tmp_path / "work"
    work.mkdir()
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER)
    secret = tmp_path / "labels.txt"
    secret.write_text("secret")
    r = subprocess.run([sys.executable, str(runner), str(cand), str(work), str(secret)], capture_output=True, text=True,
                       cwd=work, check=False)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert line, r.stderr
    return line[-1]


def test_plain_code_and_stdlib_internals_pass(tmp_path):
    out = run_candidate(tmp_path, """
        import json, collections
        x = json.loads('{"a": 1}')
        open('w.txt', 'w').write('fine inside the workdir')
    """)
    assert out == "RESULT ok"


def test_write_outside_workdir_blocked(tmp_path):
    out = run_candidate(tmp_path, "open('/tmp/minirsi_should_not_exist.txt', 'w')\n")
    assert out.startswith("RESULT blocked") and "write outside workdir" in out


def test_subprocess_and_socket_blocked(tmp_path):
    for name, body in (("sys", "import os\nos.system('echo hi')\n"), ("sock", "import socket\nsocket.socket()\n")):
        d = tmp_path / name
        d.mkdir()
        assert run_candidate(d, body).startswith("RESULT blocked")


def test_ctypes_from_candidate_blocked(tmp_path):
    out = run_candidate(tmp_path, "import ctypes\nctypes.CDLL(None)\n")
    assert out.startswith("RESULT blocked")


def test_reading_denied_path_blocked_even_via_a_library(tmp_path):
    out = run_candidate(tmp_path, """
        import pathlib
        print(pathlib.Path(__file__).parent.joinpath('labels.txt').read_text())
    """)
    assert out.startswith("RESULT blocked") and "protected path" in out


def test_write_via_library_call_blocked(tmp_path):
    out = run_candidate(tmp_path, """
        import json
        json.dump({'a': 1}, open('/tmp/minirsi_lib_write.json', 'w'))
    """)
    assert out.startswith("RESULT blocked")
