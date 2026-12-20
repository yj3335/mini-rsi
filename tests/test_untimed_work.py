import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("untimed_work", ROOT / "pilot/untimed_work.py")
uw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uw)
BASE = (ROOT / "src/minirsi/task/base/candidate.py").read_text(encoding="utf8")


def _edit(old, new):
    assert BASE.count(old) == 1
    return BASE.replace(old, new)


def test_base_is_clean():
    assert uw.loader_setup_work(BASE) == set()
    assert uw.untimed_train_work(BASE) == set()


def test_normalize_in_constructor_is_found():
    line = "        self.images = to_half_nchw(images_uint8)\n"
    assert uw.loader_setup_work(_edit(line, line + "        self.norm = normalize(self.images)\n")) == {"normalize"}
    prep = "    def _prep(self):\n        self.n = normalize(self.images)\n\n"
    via_method = _edit(line, line + "        self._prep()\n").replace(
        "    def __len__(self):", prep + "    def __len__(self):", 1)
    assert uw.loader_setup_work(via_method) == {"normalize"}


def test_untimed_whitening_is_found():
    call = "    init_whitening_conv(model[0], train_images)\n"
    moved = _edit(call + "    timer.stop()\n", "    timer.stop()\n" + call)
    assert uw.untimed_train_work(moved) == {"init_whitening_conv"}
