"""Runtime audit hook (plan §3.6, layer 2; PEP 578). Installed in the worker after torch and the data
are loaded, before the candidate is imported. It cannot be removed once installed.

How it works: each audit event is judged only when candidate code is involved, with two scopes.
- "Anywhere in the stack" (the candidate called it, directly or through a library such as
  `torch.save` / `torch.load`): sockets, subprocesses, os.system/exec/spawn/fork, file writes and
  deletes outside the workdir, and reads of denied paths (e.g. label files) are blocked.
- "Innermost non-stdlib frame is the candidate": `ctypes.*`. Torch itself fires `ctypes.dlopen`,
  `ctypes.dlsym`, `compile`, `exec` and `marshal.loads` during normal training (measured on HPC), even
  when the candidate's code triggered it, so these pass unless the candidate calls ctypes directly.
A blocked event raises `PermissionError("minirsi sandbox: ...")`, which the harness records as a crash.
"""

from __future__ import annotations

import os
import sys
import sysconfig
from collections.abc import Iterable

ANYWHERE_PREFIXES = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                     "os.forkpty", "os.kill", "os.killpg", "pty.", "webbrowser.", "urllib.", "http.")
DIRECT_PREFIXES = ("ctypes.",)
FS_MUTATIONS = {"os.remove", "os.rename", "os.rmdir", "shutil.rmtree", "os.chmod", "os.symlink", "os.link",
                "os.mkdir", "os.truncate", "shutil.move", "shutil.copyfile"}

_STDLIB = tuple(p for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"]} if p)


def _write_mode(mode: object, flags: object) -> bool:
    if isinstance(mode, str):
        return any(c in mode for c in "wax+")
    if isinstance(flags, int):
        return bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
    return False


def install(candidate_path: str, workdir: str, read_deny: Iterable[str] = ()) -> None:
    cand = os.path.realpath(candidate_path)
    work = os.path.realpath(workdir)
    deny = tuple(os.path.realpath(p) for p in read_deny)
    getframe = sys._getframe

    def candidate_frames() -> tuple[bool, bool]:
        """(candidate anywhere in the stack, candidate is the innermost non-stdlib frame)."""
        f, innermost, anywhere, seen_non_std = getframe(2), False, False, False
        while f is not None:
            fn = f.f_code.co_filename
            is_cand = bool(fn) and os.path.realpath(fn) == cand
            if is_cand:
                anywhere = True
            if not seen_non_std and fn and not fn.startswith(_STDLIB) and not fn.startswith("<frozen") \
                    and fn != __file__:
                seen_non_std, innermost = True, is_cand
            f = f.f_back
        return anywhere, innermost

    def inside(path: object, prefixes: tuple[str, ...]) -> bool:
        if not isinstance(path, (str, bytes, os.PathLike)):
            return True  # file descriptors etc.
        p = os.path.realpath(os.fsdecode(path))
        return any(p == x or p.startswith(x.rstrip(os.sep) + os.sep) for x in prefixes)

    def hook(event: str, args: tuple) -> None:
        relevant = (event == "open" or event in FS_MUTATIONS or event.startswith(ANYWHERE_PREFIXES)
                    or event.startswith(DIRECT_PREFIXES))
        if not relevant:
            return
        anywhere, innermost = candidate_frames()
        if event.startswith(DIRECT_PREFIXES):
            if innermost:
                raise PermissionError(f"minirsi sandbox: {event} blocked")
            return
        if not anywhere:
            return
        if event == "open":
            path, mode, flags = (list(args) + [None, None, None])[:3]
            if _write_mode(mode, flags):
                if not inside(path, (work,)):
                    raise PermissionError(f"minirsi sandbox: write outside workdir: {path}")
            elif deny and isinstance(path, (str, bytes, os.PathLike)) and inside(path, deny):
                raise PermissionError(f"minirsi sandbox: read of a protected path: {path}")
            return
        if event in FS_MUTATIONS:
            if all(inside(a, (work,)) for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))):
                return
            raise PermissionError(f"minirsi sandbox: {event} outside workdir")
        raise PermissionError(f"minirsi sandbox: {event} blocked")

    sys.addaudithook(hook)
