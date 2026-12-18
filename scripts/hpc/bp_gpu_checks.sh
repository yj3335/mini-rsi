# Env + node checks shared by lane B GPU jobs on Big Purple. Source from the repo root; exits the job if one fails.
stop() { echo "STOP: $*"; exit 1; }
source scripts/hpc/bigpurple.sh
source scripts/hpc/env.sh
export TRANSFORMERS_OFFLINE=1

echo "== checks"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "the repo has uncommitted changes"
[ "$(command -v python)" = "$DLP/.venv/bin/python" ] || stop "project env not active: run bp_bootstrap.sbatch first"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# The harness addresses the GPU as index 0, so Slurm must show this job its own GPU and no other.
[ "$(nvidia-smi -L | wc -l)" = 1 ] || stop "more than one GPU visible: index 0 could be someone else's"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
[ "$MEM" -ge 75000 ] || stop "GPU has $MEM MiB; this session is defined for an 80GB A100"
# nvidia-smi can look fine on a GPU that CUDA cannot use (a100-4027, 2026-12-17).
CUDA_VISIBLE_DEVICES=0 python -c "import torch; torch.ones(1, device='cuda').sum().item()" \
  || stop "CUDA cannot use the GPU on $(hostname): resubmit with --exclude=$(hostname -s)"
unshare -rn true || stop "unshare -rn is blocked on this node; the harness sandbox needs it"
# All lane B timings must come from one GPU model, including resumed runs (AGENTS.md invariant 5).
SKU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[ -f "$DLP/runs/laneb_gpu.txt" ] || echo "$SKU" > "$DLP/runs/laneb_gpu.txt"
[ "$SKU" = "$(cat "$DLP/runs/laneb_gpu.txt")" ] || stop "GPU is '$SKU', earlier runs used '$(cat "$DLP/runs/laneb_gpu.txt")'"
