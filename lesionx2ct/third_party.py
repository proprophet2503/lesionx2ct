"""Access to the building blocks of DVG-Diffusion (Xie et al., arXiv:2503.17804).

The DVG-Diffusion code has no licence file, so this repository does not redistribute it. scripts/setup_env.sh clones
the official repository at a pinned commit into third_party/DVG-Diffusion (or set LX_DVG_ROOT to another checkout of
the same commit). This module imports only the network building blocks we need:

  ddpm/new_unet3d.py                    Unet3D (coarse and denoising U-Nets)
  vq_gan_3d/model/vqgan.py              Encoder, Decoder, SamePadConv3d (CT VQGAN and the two view encoders)
  xraysyn/networks/drr_projector_new.py DRRProjector (CUDA cone-beam projector, from XraySyn, MIT licence)

Modules are loaded by file path. Importing the `ddpm` package itself would run ddpm/__init__.py, which builds CUDA
projectors at import time; that is why the diffusion wrapper (lesionx2ct/recon/model.py) is our own code.
"""
import importlib.util
import os
import subprocess
import sys

from lesionx2ct.utils import REPO_ROOT, fail

DVG_REPO_URL = "https://github.com/xiexing0916/DVG-Diffusion"
DVG_COMMIT = "46d32ee0542199a6c845e93e50ed04945650b6fc"

_cache = {}


def dvg_root():
    root = os.environ.get("LX_DVG_ROOT") or os.path.join(REPO_ROOT, "third_party", "DVG-Diffusion")
    if not os.path.isfile(os.path.join(root, "ddpm", "new_unet3d.py")):
        fail(f"DVG-Diffusion not found at {root}. Run scripts/setup_env.sh (it clones {DVG_REPO_URL} at commit "
             f"{DVG_COMMIT[:7]}) or set LX_DVG_ROOT.")
    return root


def check_commit(root=None):
    """Warn (do not fail) if the checkout is not the pinned commit."""
    root = root or dvg_root()
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if head != DVG_COMMIT:
        print(f"warning: {root} is at {head[:7]}, LesionX2CT was tested with {DVG_COMMIT[:7]}", flush=True)
    return head


def _load_by_path(name, relpath):
    if name in _cache:
        return _cache[name]
    root = dvg_root()
    if root not in sys.path:
        sys.path.append(root)  # vqgan.py imports vq_gan_3d.* with absolute imports
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, relpath))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _cache[name] = module
    return module


def unet3d_class():
    return _load_by_path("dvg_new_unet3d", os.path.join("ddpm", "new_unet3d.py")).Unet3D


def vqgan_module():
    """Upstream vqgan.py (needs pytorch-lightning at import time; nothing is downloaded unless VQGAN() is built)."""
    root = dvg_root()
    if root not in sys.path:
        sys.path.append(root)
    return importlib.import_module("vq_gan_3d.model.vqgan")  # a plain package import: nothing CUDA-only in it


def drr_projector_class():
    """The CUDA DRR projector. Needs the compiled extension `drr_projector_function` (scripts/setup_env.sh)."""
    try:
        import drr_projector_function  # noqa: F401
    except ImportError as e:
        raise ImportError("the DRR projector CUDA extension (drr_projector_function) is not installed: run "
                          "scripts/setup_env.sh on a machine with a CUDA GPU, or use projector backend 'torch' "
                          "(tests only)") from e
    return _load_by_path("dvg_drr_projector", os.path.join("xraysyn", "networks", "drr_projector_new.py")).DRRProjector
