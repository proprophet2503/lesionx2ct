#!/usr/bin/env bash
# Set up everything LesionX2CT needs: the DVG-Diffusion code (cloned, not vendored), two Python environments, the CUDA
# DRR projector and the pretrained DVG-Diffusion weights.
#
# Usage: scripts/setup_env.sh [--cpu] [--only recon|seg] [--env-dir DIR] [--skip-projector] [--skip-weights]
#   --cpu             CPU-only PyTorch, no projector build, no weights (enough for scripts/smoke_test.sh)
#   --only            set up only the reconstruction (recon) or only the segmentation (seg) environment
#   --env-dir         where the environments go (default .venv, giving .venv/recon and .venv/seg)
#   --skip-projector  do not build the CUDA projector extension
#   --skip-weights    do not download DVG_Diffusion.pt (2.2 GB)
# Needs: uv (https://docs.astral.sh/uv), git, curl. For the projector: an NVIDIA driver >= 570 and a host C++ compiler
# that nvcc 12.8 accepts (GCC <= 14; set CXX_HOST, default g++-14 if installed, else g++).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CPU=0; ONLY=all; ENV_DIR=$ROOT/.venv; SKIP_PROJ=0; SKIP_W=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --cpu) CPU=1; SKIP_PROJ=1; SKIP_W=1 ;;
    --only) ONLY=$2; shift ;;
    --env-dir) ENV_DIR=$(realpath -m "$2"); shift ;;
    --skip-projector) SKIP_PROJ=1 ;;
    --skip-weights) SKIP_W=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }

DVG_URL=https://github.com/xiexing0916/DVG-Diffusion
DVG_COMMIT=46d32ee0542199a6c845e93e50ed04945650b6fc
HF_REV=904bf509842850551057e15156da4778950c7907
W_SHA=1332871160ecb2928f36e71546cf4e827ac54e9651f579f405d7cdf6ba58c283
if [[ $CPU == 1 ]]; then TORCH_INDEX=https://download.pytorch.org/whl/cpu; SUFFIX=-cpu
else TORCH_INDEX=https://download.pytorch.org/whl/cu128; SUFFIX=; fi

make_env() {  # <name> <lock>
  local e=$ENV_DIR/$1
  [[ -x $e/bin/python ]] || uv venv -q --python 3.10 "$e"
  VIRTUAL_ENV=$e uv pip install -q --index-strategy unsafe-best-match --extra-index-url "$TORCH_INDEX" -r "$2"
  echo "environment $e ready"
}

# 1) DVG-Diffusion at the pinned commit (no licence file upstream, so it is cloned, not copied into this repository)
if [[ $ONLY != seg ]]; then
  D=$ROOT/third_party/DVG-Diffusion
  if [[ ! -d $D/.git ]]; then
    git clone -q "$DVG_URL" "$D"
  fi
  git -C "$D" fetch -q origin "$DVG_COMMIT" 2>/dev/null || true
  git -C "$D" checkout -q "$DVG_COMMIT"
  echo "DVG-Diffusion at $(git -C "$D" rev-parse --short HEAD)"
  make_env recon "$ROOT/requirements/recon$SUFFIX.lock"
fi
if [[ $ONLY != recon ]]; then make_env seg "$ROOT/requirements/seg$SUFFIX.lock"; fi

# 2) CUDA DRR projector (from XraySyn, shipped in DVG-Diffusion): nvcc 12.8 from NVIDIA's redistributable archives
if [[ $ONLY != seg && $SKIP_PROJ == 0 ]]; then
  C=$ROOT/third_party/cuda-12.8
  if [[ ! -x $C/bin/nvcc ]]; then
    T=$(mktemp -d); B=https://developer.download.nvidia.com/compute/cuda/redist; mkdir -p "$C"
    dl() { curl -sfL "$B/$1" -o "$T/$(basename "$1")" && echo "$2  $T/$(basename "$1")" | sha256sum -c --quiet -; }
    dl cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
    dl cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
    dl cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
    for f in "$T"/*.tar.xz; do tar xf "$f" --strip-components=1 -C "$C"; done
    ln -sfn lib "$C/lib64"; rm -rf "$T"
  fi
  # glibc >= 2.41 declares cospi, sinpi and rsqrt noexcept, CUDA 12.8's math_functions.h does not (fixed in 12.9)
  F=$C/include/crt/math_functions.h
  GLIBC=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
  if [[ ! -f $F.orig ]] && printf '2.41\n%s\n' "$GLIBC" | sort -V -C; then
    cp "$F" "$F.orig"
    sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(cospi|sinpi|rsqrt)f?\((double|float) x\));$/\1 noexcept (true);/' "$F"
  fi
  CXX_HOST=${CXX_HOST:-$(command -v g++-14 || command -v g++)}
  B=$(mktemp -d)
  cp "$ROOT"/third_party/DVG-Diffusion/xraysyn/networks/drr_projector/{drr_projector.cpp,dp_nearest_cuda.cu,dp_trilinear_cuda.cu} "$B"/
  cat > "$B/setup.py" <<PY
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="drr_projector_function",
      ext_modules=[CUDAExtension("drr_projector_function",
                                 ["drr_projector.cpp", "dp_nearest_cuda.cu", "dp_trilinear_cuda.cu"],
                                 extra_compile_args={"cxx": ["-O3"],
                                                     "nvcc": ["-O3", "-ccbin", "$CXX_HOST", "-Xcompiler", "-fpermissive"]})],
      cmdclass={"build_ext": BuildExtension})
PY
  # TORCH_CUDA_ARCH_LIST: default = the visible GPU (the paper used an RTX 5090, compute capability 12.0)
  (cd "$B" && CXX=$CXX_HOST CUDA_HOME=$C PATH=$C/bin:$PATH MAX_JOBS=${MAX_JOBS:-8} \
     VIRTUAL_ENV=$ENV_DIR/recon uv pip install -q --no-build-isolation .)
  rm -rf "$B"
  (cd /tmp && "$ENV_DIR/recon/bin/python" -c "import torch, drr_projector_function; assert torch.cuda.is_available(); \
print('projector OK, torch', torch.__version__, torch.cuda.get_device_name(0))")
fi

# 3) Pretrained DVG-Diffusion (LIDC-IDRI), Hugging Face xing0916/DVG-Diffusion, Apache-2.0, pinned revision
if [[ $ONLY != seg && $SKIP_W == 0 ]]; then
  W=$ROOT/weights/dvg/DVG_Diffusion.pt
  mkdir -p "$(dirname "$W")"
  if [[ ! -f $W ]]; then
    curl -fL --retry 3 -o "$W.part" "https://huggingface.co/xing0916/DVG-Diffusion/resolve/$HF_REV/DVG_Diffusion.pt"
    mv "$W.part" "$W"
  fi
  echo "$W_SHA  $W" | sha256sum -c --quiet - && echo "weights OK: $W"
fi
echo "setup done"
