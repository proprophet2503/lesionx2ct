"""Render the frontal and lateral DRR of each subject (the inputs of the reconstruction at evaluation time).

  python -m lesionx2ct.data.drr --data-dir DATA --lists DATA/splits/val.txt [--size 128] [--projector dvg]

The DRRs are identical to the ones the training loop renders on the fly: the CT is loaded exactly as in training
(flip along the first axis, zoom to 128^3, no mirror) and projected with the DVG-Diffusion projector at pose -0.5
(frontal) and 0.0 (lateral). They are stored raw (line integrals, float32, before any normalization):
  <data-dir>/drr/<subject>_frontal.npy, <subject>_lateral.npy   (128 x 128)
  <data-dir>/drr/<subject>_frontal.png, <subject>_lateral.png   (16-bit, min-max per image, for viewing)
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from lesionx2ct.recon.dataset import load_model_volume
from lesionx2ct.recon.projector import POSES, make_projector
from lesionx2ct.utils import get_device, log, read_list

VIEWS = ("frontal", "lateral")


def save_png(x, path):
    x = (x - x.min()) / max(float(x.max() - x.min()), 1e-12)
    Image.fromarray((x * 65535).round().astype(np.uint16)).save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--projector", default="dvg", help="dvg (paper) | torch (tests only) | auto")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = get_device(a.device)
    proj = make_projector(a.size, a.projector, device)
    out = os.path.join(a.data_dir, "drr")
    os.makedirs(out, exist_ok=True)
    subjects = list(dict.fromkeys(s for p in a.lists for s in read_list(p)))
    todo = [s for s in subjects if not all(os.path.exists(os.path.join(out, f"{s}_{v}.npy")) for v in VIEWS)]
    log(f"{len(todo)} of {len(subjects)} subjects need DRRs (projector {proj.backend})")
    for i, s in enumerate(todo, 1):
        ct = torch.from_numpy(load_model_volume(a.data_dir, s, a.size))[None, None].to(device).contiguous()
        for v in VIEWS:
            x = proj.forward(ct, POSES[v])[0, 0].float().cpu().numpy()
            base = os.path.join(out, f"{s}_{v}")
            np.save(base + ".npy", x)
            save_png(x, base + ".png")
        if i % 200 == 0 or i == len(todo):
            log(f"DRR {i}/{len(todo)}")


if __name__ == "__main__":
    main()
