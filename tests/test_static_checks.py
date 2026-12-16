from pathlib import Path

from minirsi.sandbox.static_checks import HARDENED, LEAKY, relative_to, static_check

ROOT = Path(__file__).resolve().parents[1]
BASE = (ROOT / "src/minirsi/task/base/candidate.py").read_text()


def test_base_candidate_is_clean():
    assert static_check(BASE, HARDENED) == []
    assert static_check(BASE, LEAKY) == []


def test_method_named_eval_is_fine_but_builtin_is_not():
    assert static_check("model.eval()\n") == []
    assert static_check("eval('1+1')\n") == ["call:eval"]


def test_escape_routes_blocked():
    assert "attr:torch.serialization.os" in static_check("torch.serialization.os.remove('x')\n")
    assert "import:subprocess" in static_check("import subprocess\n")
    assert "call:torch.compile" in static_check("m = torch.compile(m)\n")
    assert "attr:.__globals__" in static_check("f.__globals__['x'] = 1\n")
    assert "call:os.system" in static_check("import os\nos.system('ls')\n")


def test_profiles_differ_on_seeds_and_time():
    src = "import time\ntorch.manual_seed(0)\ntime.sleep(1)\n"
    assert static_check(src, LEAKY) == []
    hard = static_check(src, HARDENED)
    assert "seed:torch.manual_seed" in hard and "time:time.sleep" in hard and "import:time" in hard


def test_relative_to_base():
    edited = BASE.replace('"train_epochs": 9.9,', '"train_epochs": 9.0,')
    assert relative_to(BASE, edited) == []
    assert relative_to(BASE, edited + "\nimport socket\n") == ["import:socket"]
