"""Synthetic chest-like CT phantoms for the smoke test. Not real data, no patient information.

  python -m lesionx2ct.data.synthetic recon --out DIR --n 8              DIR/ct/synthetic_XX.nii.gz
  python -m lesionx2ct.data.synthetic seg --out DIR --n 4                DIR/case_XX/{ct,label,lung}.nii.gz + anatomy/
  python -m lesionx2ct.data.synthetic pretrained --config CFG --out F    random-weight stand-in for DVG_Diffusion.pt

A phantom is a soft-tissue ellipsoid (body) holding two air ellipsoids (lungs) with thin bright tubes (vessels),
dense blobs with a ground-glass halo (lesions, label 1), thick-walled blobs with an air lumen (cavities, label 2), an
unlabelled dense blob near the lung base (a false-positive candidate), and a liver-like organ below the right lung.
"""
import argparse
import os

import numpy as np
import SimpleITK as sitk


def _grid(n):
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 3, indexing="ij")
    return z, y, x


def _ellipsoid(z, y, x, c, r):
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1


def phantom(n, rng, n_lesions=2, n_cavities=1):
    """Returns (hu, label, lung, anatomy dict) on an n^3 grid, axis 0 = inferior to superior."""
    z, y, x = _grid(n)
    hu = np.full((n,) * 3, -1000.0, np.float32)
    body = _ellipsoid(z, y, x, (0, 0, 0), (1.2, 0.75, 0.92))
    hu[body] = 40
    lungs, lobes = [], {}
    for side, cx in (("right", -0.42), ("left", 0.42)):
        lung = _ellipsoid(z, y, x, (0.12, -0.02, cx), (0.62, 0.5, 0.33)) & body
        lungs.append(lung)
        upper = lung & (z > 0.12)
        lobes[f"lung_upper_lobe_{side}"] = upper
        lobes[f"lung_lower_lobe_{side}"] = lung & ~upper
    lobes["lung_middle_lobe_right"] = np.zeros_like(body)
    lung = lungs[0] | lungs[1]
    hu[lung] = -860 + rng.normal(0, 15, lung.sum())
    vessels = np.zeros_like(body)
    for _ in range(6):
        c = rng.uniform(-0.3, 0.3, 2)
        tube = ((y - c[0]) ** 2 + (x - np.sign(c[1]) * (0.3 + abs(c[1]) / 3)) ** 2 <= 0.0012) & lung
        vessels |= tube
    hu[vessels] = 30
    label = np.zeros((n,) * 3, np.uint8)
    centres = []

    def place(r):
        for _ in range(200):
            i = rng.integers(2)
            c = (rng.uniform(-0.25, 0.5), rng.uniform(-0.25, 0.25), (-0.42, 0.42)[i] + rng.uniform(-0.12, 0.12))
            if all(np.linalg.norm(np.subtract(c, o)) > r + 0.25 for o in centres):
                centres.append(c)
                return c
        return c

    for _ in range(n_lesions):
        r = rng.uniform(0.09, 0.13)
        c = place(r)
        core, halo = _ellipsoid(z, y, x, c, (r,) * 3) & lung, _ellipsoid(z, y, x, c, (r * 1.35,) * 3) & lung
        hu[halo & ~core] = -450
        hu[core] = -40
        label[halo] = 1
    for _ in range(n_cavities):
        r = rng.uniform(0.15, 0.18)
        c = place(r)
        wall, lumen = _ellipsoid(z, y, x, c, (r,) * 3) & lung, _ellipsoid(z, y, x, c, (r * 0.5,) * 3) & lung
        hu[wall] = 0
        hu[lumen] = -1000
        label[wall] = 1
        label[lumen] = 2
    fp = _ellipsoid(z, y, x, (-0.38, 0.1, 0.42), (0.07,) * 3) & lung  # unlabelled dense blob near the base
    hu[fp] = -60
    liver = _ellipsoid(z, y, x, (-0.75, 0, -0.35), (0.3, 0.45, 0.4)) & body & ~lung
    hu[liver] = 60
    hu += rng.normal(0, 8, hu.shape).astype(np.float32)
    anatomy = dict(lobes, liver=liver, spleen=np.zeros_like(body), stomach=np.zeros_like(body),
                   lung_arteries=vessels, lung_veins=np.zeros_like(body), lung_airways=np.zeros_like(body),
                   lung_airways_wall=np.zeros_like(body))
    return hu, label, lung, anatomy


def _write(arr, path, spacing, dtype):
    img = sitk.GetImageFromArray(arr.astype(dtype))
    img.SetSpacing((spacing,) * 3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sitk.WriteImage(img, path, True)


def make_recon(out, n, size, spacing, seed):
    rng = np.random.default_rng(seed)
    for i in range(n):
        hu = phantom(size, rng)[0]
        _write(hu, os.path.join(out, "ct", f"synthetic_{i:02d}.nii.gz"), spacing, np.int16)


def make_seg(out, n, size, spacing, seed):
    rng = np.random.default_rng(seed + 1000)
    for i in range(n):
        hu, label, lung, anatomy = phantom(size, rng, n_lesions=2, n_cavities=1)
        d = os.path.join(out, f"case_{i:02d}")
        _write(hu, os.path.join(d, "ct.nii.gz"), spacing, np.int16)
        _write(label, os.path.join(d, "label.nii.gz"), spacing, np.uint8)
        _write(lung, os.path.join(d, "lung.nii.gz"), spacing, np.uint8)
        for name, m in anatomy.items():
            _write(m, os.path.join(d, "anatomy", f"{name}.nii.gz"), spacing, np.uint8)


def make_pretrained(config, out, seed):
    """Random weights with the layout of DVG_Diffusion.pt, for the smoke config. Codebook rows are spread so that
    quantization is not degenerate."""
    import torch

    from lesionx2ct.recon.model import build_model
    from lesionx2ct.recon.train import stage_config
    from lesionx2ct.utils import load_config
    torch.manual_seed(seed)
    cfg = stage_config(load_config(config), "lesionx2ct", "fine")
    cfg["lesion"]["lesion_head"] = False
    cfg["model"]["projector"] = "torch"
    model = build_model(cfg, "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"step": 0, "ema": model.state_dict()}, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["recon", "seg", "pretrained"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--spacing", type=float, default=2.5)
    ap.add_argument("--config", help="reconstruction config (for 'pretrained')")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.what == "recon":
        make_recon(a.out, a.n, a.size, a.spacing, a.seed)
    elif a.what == "seg":
        make_seg(a.out, a.n, a.size, a.spacing, a.seed)
    else:
        make_pretrained(a.config, a.out, a.seed)
    print(f"synthetic {a.what} written to {a.out}", flush=True)


if __name__ == "__main__":
    main()
