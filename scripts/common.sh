# Shared helpers for the scripts in this folder (sourced, not run).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
ENV_DIR=${LX_ENV_DIR:-$ROOT/.venv}
PY_RECON=$ENV_DIR/recon/bin/python
PY_SEG=$ENV_DIR/seg/bin/python

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[$(date '+%H:%M:%S')] $*"; }

need_python() {  # <python> <name>
  [[ -x $1 ]] || die "environment '$2' not found at $1, run scripts/setup_env.sh first (or set LX_ENV_DIR)"
}

# --gpu N selects one GPU, --gpu cpu runs on the CPU. Sets DEVICE (auto | cpu) and TS_DEVICE (gpu | cpu).
set_gpu() {
  if [[ $1 == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""; DEVICE=cpu; TS_DEVICE=cpu
  else
    export CUDA_VISIBLE_DEVICES=$1; DEVICE=auto; TS_DEVICE=gpu
  fi
}

# run at lower CPU priority so shared machines stay responsive
run() { log "$*"; nice -n "${LX_NICE:-10}" "$@"; }
