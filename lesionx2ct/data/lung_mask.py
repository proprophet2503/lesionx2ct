"""Lung masks.

  lungmask   LungMask R231 (Hofmanninger et al., 2020), the model used in the paper for the dense-tissue prior and
             the reconstruction metrics. It downloads its weights on first use.
  threshold  a simple air-threshold mask (< -400 HU, not connected to the outside air, at most 3 components). Used by
             the smoke test, and as a fallback. Not what the paper used.

Command line (reconstruction data): writes <data-dir>/lung/<subject>.npy, bool, 128^3, in model orientation.
  python -m lesionx2ct.data.lung_mask --data-dir DATA --lists DATA/splits/train.txt DATA/splits/val.txt
"""
import argparse
import os

import numpy as np

from lesionx2ct.utils import log, read_list

_inferer = {}


def lungmask_r231(hu, spacing_mm):
    """hu: (z, y, x) array, spacing_mm: (x, y, z) or a scalar. Returns a bool lung mask (left + right)."""
    import SimpleITK as sitk
    from lungmask import LMInferer
    if "r231" not in _inferer:
        _inferer["r231"] = LMInferer(modelname="R231", tqdm_disable=True)
    img = sitk.GetImageFromArray(np.asarray(hu).astype(np.int16))
    img.SetSpacing(tuple(float(s) for s in np.broadcast_to(spacing_mm, 3)))
    return _inferer["r231"].apply(img) > 0


def lungmask_image(image):
    """LungMask R231 on a SimpleITK image (any orientation; LungMask reorients internally)."""
    from lungmask import LMInferer
    if "r231" not in _inferer:
        _inferer["r231"] = LMInferer(modelname="R231", tqdm_disable=True)
    return _inferer["r231"].apply(image) > 0


def threshold_lung(hu):
    from lesionx2ct.data.masks import body_and_lung
    return body_and_lung(np.asarray(hu, np.float32))[1]


def compute(hu, spacing_mm, backend):
    if backend == "lungmask":
        return lungmask_r231(hu, spacing_mm)
    if backend == "threshold":
        return threshold_lung(hu)
    raise ValueError(f"unknown lung mask backend '{backend}' (lungmask | threshold)")


def main():
    from lesionx2ct.recon.dataset import load_model_volume
    from lesionx2ct.recon.model import model_to_hu
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--cube-mm", type=float, default=320.0)
    ap.add_argument("--backend", default="lungmask")
    a = ap.parse_args()
    out = os.path.join(a.data_dir, "lung")
    os.makedirs(out, exist_ok=True)
    subjects = list(dict.fromkeys(s for p in a.lists for s in read_list(p)))
    for i, s in enumerate(subjects, 1):
        path = os.path.join(out, f"{s}.npy")
        if os.path.exists(path):
            continue
        hu = model_to_hu(load_model_volume(a.data_dir, s, a.size))
        m = compute(hu, a.cube_mm / a.size, a.backend)
        np.save(path + ".tmp.npy", m.astype(bool))
        os.replace(path + ".tmp.npy", path)
        if i % 50 == 0 or i == len(subjects):
            log(f"lung masks {i}/{len(subjects)}")


if __name__ == "__main__":
    main()
