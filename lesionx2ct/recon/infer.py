"""Reconstruct a CT from a frontal and a lateral view.

  python -m lesionx2ct.recon.infer --frontal F --lateral L --model RUN/selected.pt \
      --pretrained weights/dvg/DVG_Diffusion.pt --out ct_reconstructed.nii.gz [--seed 0]

The views must follow the orientation of the DRRs written by prepare_data (lesionx2ct.data.drr): frontal = pose -0.5,
lateral = pose 0.0 of the DVG-Diffusion projector. The paper evaluates DRR inputs only; real radiographs differ in
contrast, scatter and positioning and have not been evaluated.

Output: a 3D NIfTI in HU (int16), on the model grid (128^3). The volume is flipped back to the stored CT orientation
(LPS, first array axis = inferior to superior) and written with isotropic spacing cube_mm / 128 (2.5 mm for the default
320 mm cube; subjects whose cube was enlarged during preparation had a larger true voxel size).
"""
import argparse
import os

import numpy as np
import SimpleITK as sitk

from lesionx2ct.recon.common import load_trained_model, load_view
from lesionx2ct.recon.model import model_to_hu
from lesionx2ct.utils import get_device, log, seed_everything, strict_fp32


def write_volume(vol01, path, flip_axes, spacing_mm):
    """vol01: (z, y, x) model intensity in model orientation."""
    v = np.flip(vol01, axis=tuple(flip_axes)) if flip_axes else vol01
    hu = np.round(model_to_hu(v.astype(np.float32))).astype(np.int16)
    img = sitk.GetImageFromArray(np.ascontiguousarray(hu))
    img.SetSpacing((spacing_mm,) * 3)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sitk.WriteImage(img, path, True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frontal", required=True)
    ap.add_argument("--lateral", required=True)
    ap.add_argument("--model", required=True, help="trained LesionX2CT checkpoint (selected.pt of the fine stage)")
    ap.add_argument("--pretrained", required=True, help="DVG_Diffusion.pt (frozen VQGANs and view encoders)")
    ap.add_argument("--out", required=True, help="output .nii.gz")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--projector", default=None, help="override the projector backend (dvg | torch | auto)")
    a = ap.parse_args()

    device = get_device(a.device)
    strict_fp32()
    model, ck = load_trained_model(a.model, a.pretrained, device, a.projector)
    if ck["stage"] != "fine":
        raise SystemExit(f"{a.model} is a {ck['stage']} checkpoint; use the selected checkpoint of the fine stage")
    size = model.input_size
    fr, la = load_view(a.frontal, size).to(device), load_view(a.lateral, size).to(device)
    seed_everything(a.seed)
    log(f"reconstructing ({model.num_timesteps} DDPM steps, device {device}, projector {model.projector.backend})")
    vol = model.reconstruct_from_views(fr, la)[0, 0].float().cpu().numpy()
    d = ck["config"]["data"]
    write_volume(vol, a.out, d["flip_axes"], float(d["cube_mm"]) / size)
    log(f"wrote {a.out} ({size}^3, {float(d['cube_mm']) / size:.2f} mm)")


if __name__ == "__main__":
    main()
