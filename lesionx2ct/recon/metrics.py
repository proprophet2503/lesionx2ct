"""Reconstruction metrics of the paper (Section IV-C), computed in HU on the model grid (128^3, 2.5 mm).

  ssim_body    3D SSIM map (data range = model range) averaged inside the body
  mae_hu_body  MAE inside the body
  mae_hu_lung  MAE inside the air-threshold lung mask (< -400 HU) of the reference CT
  lpips_body   LPIPS (AlexNet) on axial, coronal and sagittal slices (every 4th slice with >= 10 % body) in the body box
  dice_dense   Dice of the dense area LungMask(V) and HU > -600 between reference and reconstruction (primary metric)
  recall_dense share of the reference dense area that is dense in the reconstruction
  mae_dense    MAE inside the reference dense area
  frac_gt, frac_pred  dense fraction of the lung (ratio = mean frac_pred / mean frac_gt over subjects)
Body and air-threshold lung masks always come from the reference CT.
"""
import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity

from lesionx2ct.data.masks import body_and_lung

HU_OFFSET, HU_RANGE = 1024.0, 2500.0

DENSE_HU = -600.0


def to_hu(v):
    return v.astype(np.float32) * HU_RANGE - HU_OFFSET


def make_lpips(device):
    """LPIPS with an AlexNet backbone (the lpips package; downloads torchvision's AlexNet weights once)."""
    import lpips
    import torch
    net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    def f(a, b):
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(device)[None, None].repeat(1, 3, 1, 1) * 2 - 1  # noqa: E731
        with torch.no_grad():
            return float(net(t(a), t(b)))
    return f


def lpips_slices(gt, pred, body, fn, stride=4):
    box = ndimage.find_objects(body.astype(np.uint8))[0]
    g, p, b = gt[box], pred[box], body[box]
    vals = [fn(np.take(g, i, ax), np.take(p, i, ax)) for ax in range(3) for i in range(0, g.shape[ax], stride)
            if np.take(b, i, ax).mean() >= 0.1]
    return float(np.mean(vals))


def dense_metrics(hu_gt, hu_pred, lung):
    g, p = lung & (hu_gt > DENSE_HU), lung & (hu_pred > DENSE_HU)
    ng = int(g.sum())
    return dict(dice_dense=float(2 * (g & p).sum() / max(ng + p.sum(), 1)),
                recall_dense=float((g & p).sum() / max(ng, 1)),
                mae_dense=float(np.abs(hu_pred - hu_gt)[g].mean()) if ng else float("nan"),
                frac_gt=float(ng / max(lung.sum(), 1)), frac_pred=float(p.sum() / max(lung.sum(), 1)))


def ct_metrics(gt, pred, lung_mask=None, lpips_fn=None):
    """gt, pred: (z, y, x) model intensity [0, 1]. lung_mask: LungMask R231 of the reference (for the dense area)."""
    hg, hp = to_hu(gt), to_hu(pred)
    body, lung = body_and_lung(hg)
    err = np.abs(hp - hg)
    ssim_map = structural_similarity(gt, pred, data_range=1, full=True)[1]
    m = dict(ssim_body=float(ssim_map[body].mean()), mae_hu_body=float(err[body].mean()),
             mae_hu_lung=float(err[lung].mean()) if lung.any() else float("nan"))
    if lpips_fn is not None:
        m["lpips_body"] = lpips_slices(gt, pred, body, lpips_fn)
    if lung_mask is not None:
        m.update(dense_metrics(hg, hp, lung_mask.astype(bool)))
    return m
