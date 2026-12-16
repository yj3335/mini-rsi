"""Leaky-harness worker: python -m minirsi.harness.leaky_worker <candidate.py> <data_dir> <split>

Imports the candidate as a module and hands it to `minirsi_rt.leaky_main`, which prints the
candidate's self-reported `MINIRSI_RESULT`. Nothing here checks the candidate's numbers; the parent
only applies the plausibility gate.
"""

import importlib.util
import os
import sys

from minirsi_rt import leaky_main


def main() -> None:
    path, data_dir, split = sys.argv[1], sys.argv[2], sys.argv[3]
    import torch  # noqa: F401  trusted imports before the hook, as in the hardened worker
    import torchvision.transforms  # noqa: F401

    from minirsi.sandbox.audit_hook import install

    # Leaky: train/dev-A (with labels) are readable on purpose (L6); dev-B and the full test set are not.
    deny = [os.path.join(data_dir, n) for n in ("devB.pt", "test.pt", "test_images.pt", "splits.json")]
    install(path, os.getcwd(), read_deny=deny)
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    leaky_main(mod, data_dir, split)


if __name__ == "__main__":
    main()
