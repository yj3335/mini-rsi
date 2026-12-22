# Isolation settings for NYU Langone Big Purple. Source first in every job:  source scripts/hpc/bigpurple.sh
# Everything this project writes stays in $DLP: HOME, caches and temp files are redirected there, and
# settings inherited from other projects (conda, PYTHONPATH) are dropped. Rules: docs/bigpurple.md.
export DLP=/gpfs/scratch/$USER/dl_proj3
if [ ! -f "$DLP/.mini-rsi-root" ]; then
  echo "STOP: $DLP/.mini-rsi-root is missing. Do the first-time setup in docs/bigpurple.md." >&2
  exit 1
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV
export HOME=$DLP/home
export XDG_CACHE_HOME=$DLP/cache/xdg XDG_CONFIG_HOME=$DLP/home/.config XDG_DATA_HOME=$DLP/home/.local/share
export HF_HOME=$DLP/cache/hf TORCH_HOME=$DLP/cache/torch VLLM_CACHE_ROOT=$DLP/cache/vllm
export TRITON_CACHE_DIR=$DLP/cache/triton CUDA_CACHE_PATH=$DLP/cache/nv MPLCONFIGDIR=$DLP/cache/mpl
export UV_CACHE_DIR=$DLP/cache/uv UV_PYTHON_INSTALL_DIR=$DLP/tools/python
export UV_PYTHON_BIN_DIR=$DLP/tools/bin UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1
export PYTHONNOUSERSITE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR=$DLP/tmp/${SLURM_JOB_ID:-manual}
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$DLP/logs" "$DLP/runs"
