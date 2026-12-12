#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source job_environment.sh
if [[ -r /mnt/home/.bashrc ]]; then tau_source_bashrc /mnt/home/.bashrc; fi
set -euo pipefail
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled MPLBACKEND=Agg
for key in XDG_CACHE_HOME HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE PIP_CACHE_DIR TMPDIR HF_XET_CACHE HF_ASSETS_CACHE CUDA_CACHE_PATH TORCHINDUCTOR_CACHE_DIR TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR UV_CACHE_DIR WANDB_CACHE_DIR MPLCONFIGDIR; do export "$key=$EXPERIMENT_RUN_ROOT/cache/$key"; done
py=/opt/conda/bin/python
"$py" storage_preflight.py --mount /mnt/home --required-free-gib 192 --output "$EXPERIMENT_RUN_ROOT/storage_preflight.json"
export PYTHONPATH="$PWD:/mnt/home/generic_consformer/gencsp_20261208_192723/dedicated1479/packages"
export TMPDIR="$(mktemp -d /tmp/finalsudoku.XXXXXXXX)"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT
"$py" lane.py "$1" 2> >(tee -a "$EXPERIMENT_RUN_ROOT/worker.stderr.log" >&2)
