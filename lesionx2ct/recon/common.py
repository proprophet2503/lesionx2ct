"""Loading trained reconstruction models and input views."""
import os

import numpy as np
import torch

from lesionx2ct.recon.model import build_model
from lesionx2ct.recon.train import CKPT_FORMAT


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} is not a LesionX2CT reconstruction checkpoint")
    return ck


def load_trained_model(ckpt_path, pretrained, device, projector=None):
    """A checkpoint stores only the children it trained (EMA weights) plus its config; the frozen parts come from
    the pretrained DVG-Diffusion file. The lesion head is training-only and is not built."""
    ck = load_checkpoint(ckpt_path)
    cfg = dict(ck["config"])
    cfg["model"] = dict(cfg["model"])
    if projector:
        cfg["model"]["projector"] = projector
    cfg["lesion"] = {**cfg.get("lesion", {}), "lesion_head": False, "lambda_seg": 0.0}
    model = build_model(cfg, device)
    model.load_pretrained(pretrained)
    model.load_children({k: v for k, v in ck["ema"].items() if not k.startswith("lesion_head.")})
    model.set_stage(ck["stage"])
    return model.eval(), ck


def corrupted(ckpt_path, limit=10.0):
    """A checkpoint whose U-Net weights are non-finite or exceed |w| > limit (healthy: about 2.6) is unusable."""
    ck = load_checkpoint(ckpt_path)
    return any((not torch.isfinite(v).all()) or float(v.abs().max()) > limit for k, v in ck["ema"].items()
               if k.startswith(("fine_model", "fit_model")) and v.is_floating_point())


def load_view(path, size):
    """A 2D view as float32 (size, size): .npy (raw DRR line integrals), .png/.jpg/.tif, .nii/.nii.gz or .dcm.
    Intensity scale does not matter (each view is min-max normalized). Non-square images are center-cropped to a
    square, then resized bilinearly."""
    p = path.lower()
    if p.endswith(".npy"):
        img = np.load(path).astype(np.float32)
    elif p.endswith((".nii", ".nii.gz", ".dcm", ".mha", ".nrrd")):
        import SimpleITK as sitk
        img = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        img = img.reshape(img.shape[-2:]) if img.ndim == 3 and img.shape[0] == 1 else img
    else:
        from PIL import Image
        img = np.asarray(Image.open(path).convert("F"), dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"{path}: expected a 2D image, got shape {img.shape}")
    if not np.isfinite(img).all() or img.max() <= img.min():
        raise ValueError(f"{path}: image is constant or has NaN/inf values")
    h, w = img.shape
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    t = torch.from_numpy(np.ascontiguousarray(img))[None, None]
    if s != size:
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t


def drr_paths(drr_dir, subject):
    return [os.path.join(drr_dir, f"{subject}_{v}.npy") for v in ("frontal", "lateral")]
