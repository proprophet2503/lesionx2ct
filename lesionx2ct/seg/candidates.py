"""Lesion candidates from HU and shape inside the lung (paper, Section III-E, stage 1).

  repair_lung_mask  close gaps along z (5 slices), fill holes per axial slice, dilate 2 voxels (keeps subpleural
                    consolidation that an air-threshold lung mask leaves out)
  dense_core        voxels with -500 < HU <= 200 in the lung, minus tubular structures (vessels) found with a
                    multiscale Hessian filter (sigma 2 and 3 mm), components >= 30 voxels
  grow              geodesic growth of the dense core by k voxels into voxels above a HU threshold (ground-glass halo)

Hessian filter: Li Q, Sone S, Doi K, Med Phys 30(8), 2003. Eigenvalues sorted |l1| <= |l2| <= |l3|, scaled by sigma^2:
  dot  = l1^2 / |l3|                if l1, l2, l3 < 0  (bright blob)
  line = |l2| (|l2| - |l1|) / |l3|  if l2, l3 < 0      (bright tube, a vessel)
A voxel is removed as a vessel if line > 40 and line > 1.5 dot.
"""
import numpy as np
from scipy import ndimage as ndi

B3 = np.ones((3, 3, 3), bool)


def repair_lung_mask(lung):
    lung = ndi.binary_closing(lung, np.ones((5, 1, 1), bool))
    lung = np.stack([ndi.binary_fill_holes(s) for s in lung])
    return ndi.binary_dilation(lung, iterations=2)


def hessian_eig(hu, sigma, mask):
    """Hessian eigenvalues (scaled by sigma^2) at the voxels of mask, (N, 3), sorted by absolute value."""
    idx = np.nonzero(mask)
    H = np.empty((len(idx[0]), 3, 3), np.float32)
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
        order = [0, 0, 0]
        order[i] += 1
        order[j] += 1
        d = ndi.gaussian_filter(hu, sigma, order=order, mode="nearest")[idx] * sigma ** 2
        H[:, i, j] = d
        H[:, j, i] = d
    ev = np.linalg.eigvalsh(H)
    return np.take_along_axis(ev, np.argsort(np.abs(ev), axis=1), 1)


def dot_line(ev):
    a1, a2, a3 = np.abs(ev[:, 0]), np.abs(ev[:, 1]), np.abs(ev[:, 2]) + 1e-6
    neg23 = (ev[:, 1] < 0) & (ev[:, 2] < 0)
    dot = np.where(neg23 & (ev[:, 0] < 0), a1 ** 2 / a3, 0.0)
    line = np.where(neg23, a2 * (a2 - a1) / a3, 0.0)
    return dot.astype(np.float32), line.astype(np.float32)


def dense_core(hu, lung, spacing_mm, cfg):
    """cfg: the 'core' section of configs/segmentation.yaml. spacing_mm: isotropic working spacing."""
    dense = lung & (hu > cfg["hu_min"]) & (hu <= cfg["hu_max"])
    if not lung.any():
        return dense
    box = ndi.find_objects(lung.astype(np.uint8))[0]
    box = tuple(slice(max(0, b.start - 6), min(n, b.stop + 6)) for b, n in zip(box, hu.shape))
    act = dense[box].copy()
    if not act.any():
        return dense
    dot = np.zeros(act.sum(), np.float32)
    line = dot.copy()
    for sigma_mm in cfg["hessian_sigmas_mm"]:
        d, ln = dot_line(hessian_eig(hu[box] + 800, sigma_mm / spacing_mm, act))
        dot, line = np.maximum(dot, d), np.maximum(line, ln)
    sub = dense[box]
    sub[act] = ~((line > cfg["line_threshold"]) & (line > cfg["line_over_dot"] * dot))
    dense[box] = sub
    lab, _ = ndi.label(dense)
    return dense & (np.bincount(lab.ravel())[lab] >= cfg["min_voxels"])


def grow(core, hu, lung, hu_threshold, iterations):
    if hu_threshold is None or iterations == 0:
        return core
    return ndi.binary_dilation(core, iterations=iterations, mask=lung & (hu > hu_threshold)) | core
