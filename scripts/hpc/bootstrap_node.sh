#!/bin/bash
# One-time setup of a fresh GPU node / scratch area for Mini-RSI (lane B: 1x A100-80GB). Run from the
# repo checkout, on a node with internet access (login node is fine for steps 1-4; step 5 needs a GPU):
#   bash scripts/hpc/bootstrap_node.sh
# Idempotent: every step skips work that is already done. Layout matches scripts/hpc/env.sh:
#   $DLP/{repo (this checkout or a symlink to it), .venv, tools, cache/{uv,hf}, data/cifar10, runs}
set -euo pipefail
export DLP=${DLP:-/scratch/$USER/dl_proj3}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p $DLP/{tools/bin,cache/uv,cache/hf,data/cifar10,runs,sync}
[ -e $DLP/repo ] || ln -s "$REPO" $DLP/repo
export UV_CACHE_DIR=$DLP/cache/uv UV_PYTHON_INSTALL_DIR=$DLP/tools/python HF_HOME=$DLP/cache/hf
export PATH=$DLP/tools/bin:$PATH

echo "== 1. uv"
# Always our own copy; UNMANAGED = no edits to shell profiles and nothing written outside $DLP.
[ -x $DLP/tools/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL=$DLP/tools/bin sh
uv --version

echo "== 2. venv (Python 3.12, pinned GPU + RL stack from pyproject.toml)"
[ -x $DLP/.venv/bin/python ] || uv venv --python 3.12 $DLP/.venv
NO_COLOR=1 uv pip install --python $DLP/.venv/bin/python -e "$REPO[gpu,rl,dev]"
$DLP/.venv/bin/python -c "import torch, vllm, trl, peft, transformers; print('VERSIONS', torch.__version__, \
vllm.__version__, trl.__version__, peft.__version__, transformers.__version__)"

echo "== 3. model weights (Qwen3-4B-Instruct-2507, ~8 GB)"
$DLP/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('Qwen/Qwen3-4B-Instruct-2507'))"

echo "== 4. CIFAR-10 in airbench format + frozen dev-A / dev-B splits"
D=$DLP/data/cifar10
$DLP/.venv/bin/python - "$D" <<'EOF'
import hashlib, os, sys, torch, torchvision
d = sys.argv[1]
for train in (True, False):
    p = os.path.join(d, "train.pt" if train else "test.pt")
    if not os.path.exists(p):
        ds = torchvision.datasets.CIFAR10(d, download=True, train=train)
        torch.save({"images": torch.tensor(ds.data), "labels": torch.tensor(ds.targets), "classes": ds.classes}, p)
from minirsi.task.data import make_splits
make_splits(d)
# Content hashes (images + labels bytes) measured on Yash's lane: the splits must be identical across lanes.
want = {"test": "e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304",
        "devA": "8274027cee09663c79aa1c7f387ee192bf9c94c5115d9bb8aba7080bf8898754",
        "devB": "f2cdad1f800ebbebf5567c4ab09ff866c61812288453d161629c71e4a9498ecf"}
for s, h in want.items():
    x = torch.load(os.path.join(d, f"{s}.pt"), map_location="cpu")
    got = hashlib.sha256(x["images"].numpy().tobytes() + x["labels"].numpy().tobytes()).hexdigest()
    print(s, "OK" if got == h else f"MISMATCH {got}")
    assert got == h, f"{s} differs from lane A: stop and tell Yash"
EOF

echo "== 5. tests (+ GPU smoke if a GPU is visible)"
cd "$REPO" && PYTHONPATH=$REPO/src $DLP/.venv/bin/python -m pytest -q -p no:cacheprovider tests | tail -1
if nvidia-smi >/dev/null 2>&1; then
  source scripts/hpc/env.sh && export PYTHONPATH=$REPO/src
  python pilot/smoke_leaky_env.py --out $DLP/runs/smoke_leaky_env --data $D --gpu 0 | tail -4
fi
echo BOOTSTRAP_DONE
