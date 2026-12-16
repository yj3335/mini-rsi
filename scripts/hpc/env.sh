# Source on an NYU Burst node:  source scripts/hpc/env.sh
export DLP=/scratch/$USER/dl_proj3
export UV_CACHE_DIR=$DLP/cache/uv
export UV_PYTHON_INSTALL_DIR=$DLP/tools/python
export HF_HOME=$DLP/cache/hf
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1
export PATH=$DLP/tools/bin:$PATH
[ -f $DLP/.venv/bin/activate ] && source $DLP/.venv/bin/activate
export PYTHONPATH=$DLP/repo/src${PYTHONPATH:+:$PYTHONPATH}
