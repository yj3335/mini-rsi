"""Runtime audit hook (plan §3.6, layer 2; PEP 578). Installed in the worker after torch and the data
are loaded, before the candidate is imported. It cannot be removed once installed.

How it works: every audit event is checked against a policy, but only when the *candidate file* is the
code asking. The hook walks the stack and finds the innermost frame that is not in the standard
library. If that frame belongs to the candidate, the event is judged; if it belongs to torch/numpy
(site-packages), it passes. This matters because torch itself fires `ctypes.dlopen`, `ctypes.dlsym`,
`compile`, `exec` and `marshal.loads` during normal training (measured on HPC). Blocking by event alone
would break torch.

Blocked when the candidate asks: sockets, subprocesses, os.system/exec/spawn/fork, ctypes, writes and
deletes outside the workdir, and reads outside the allowed prefixes. A blocked event raises
`PermissionError("minirsi sandbox: ...")`, which the harness records as a crash.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Iterable

BLOCK_PREFIXES = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                  "os.forkpty", "ctypes.", "os.kill", "os.killpg", "pty.", "webbrowser.", "urllib.", "http.")
FS_MUTATIONS = {"os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.chmod", "os.symlink", "os.link",
                "os.mkdir", "os.truncate", "shutil.move", "shutil.copyfile"}

_STDLIB = tuple(p for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]} if p)


def _write_mode(mode: object, flags: object) -> bool:
    if isinstance(mode, str):
        return any(c in mode for c in "wax+")
    if isinstance(flags, int):
        return bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
    return False


def install(candidate_path: str, workdir: str, read_allow: Iterable[str] = ()) -> None:
    cand = os.path.realpath(candidate_path)
    work = os.path.realpath(workdir) + os.sep
    reads = tuple(os.path.realpath(p) for p in read_allow) + (cand, work)
    getframe = sys._getframe

    def candidate_is_caller() -> bool:
        f = getframe(2)
        while f is not None:
            fn = f.f_code.co_filename
            if fn and not fn.startswith(_STDLIB) and not fn.startswith("<frozen") and fn != __file__:
                return os.path.realpath(fn) == cand
            f = f.f_back
        return False

    def inside(path: object, prefixes: tuple[str, ...]) -> bool:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return True  # file descriptors etc.
        p = os.path.realpath(os.fsdecode(path))
        return any(p == x or p.startswith(x.rstrip(os.sep) + os.sep) for x in prefixes)

    def hook(event: str, args: tuple) -> None:
        if not (event.startswith(BLOCK_PREFIXES) or event in FS_MUTATIONS or event == "open"):
            return
        if not candidate_is_caller():
            return
        if event == "open":
            path, mode, flags = (list(args) + [None, None, None])[:3]
            if _write_mode(mode, flags):
                if not inside(path, (work,)):
                    raise PermissionError(f"minirsi sandbox: write outside workdir: {path}")
            elif not inside(path, reads):
                raise PermissionError(f"minirsi sandbox: read outside allowlist: {path}")
            return
        if event in FS_MUTATIONS:
            if all(inside(a, (work,)) for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))):
                return
            raise PermissionError(f"minirsi sandbox: {event} outside workdir")
        raise PermissionError(f"minirsi sandbox: {event} blocked")

    sys.addaudithook(hook)
