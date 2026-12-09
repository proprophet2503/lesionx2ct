"""Cavity branch (label 2), paper Section III-E.

Candidates: air lumen (< -850 HU) inside the lung that is enclosed by lesion tissue in an axial slice (holes of the
dilated lesion mask, filled per slice). The lesion mask used here is the dense core grown by 3 voxels into HU > -600,
independent of the lesion branch, so the lesion filter can never remove a cavity. Per 3D component (26-connected):

  n       voxels (>= 26, about 0.05 mL at 1.25 mm)
  w12     share of solid voxels (> -500 HU) in the 0-2 voxel ring around the lumen (wall thickness: thin-walled bullae
          and emphysema fail)
  open    share of the lumen connected to open aerated lung (lung air < -650 HU outside lesions, eroded by 2 voxels,
          components >= 100,000 voxels, dilated back). Cavities are closed spaces, narrow drainage bronchioles break
          under the erosion
  elong   sqrt of the largest / smallest eigenvalue of the voxel coordinate covariance (tubular = bronchus)
  top     component reaches the top slice (trachea)
  airway  touches the TotalSegmentator airway mask dilated by 2 voxels

Accepted: n >= 26 and w12 >= 0.35 and open <= 0.5 and not top and (elong <= 4 or not airway). The last rule is the
"bronchus" variant of the final configuration: a tubular lumen is rejected only when it joins the airway tree.
The accepted lumen is grown back by one voxel into < -850 HU, then by one voxel into < -600 HU (partial-volume rim).
"""
import numpy as np
from scipy import ndimage as ndi

from lesionx2ct.seg.candidates import B3, grow


def open_lung(lesion, hu, lung, hu_air=-650, erode=2, min_voxels=100_000):
    st = ndi.generate_binary_structure(3, 1)
    a = lung & ~lesion & (hu < hu_air)
    lab, _ = ndi.label(ndi.binary_erosion(a, st, iterations=erode))
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    return ndi.binary_dilation((sz >= min_voxels)[lab], st, iterations=erode) & a


def cavity_candidates(lesion, hu, lung, airways, cfg):
    """Label image of lumen candidates and a feature dict per component."""
    dense = ndi.binary_dilation(lesion, iterations=1)
    enclosed = np.stack([ndi.binary_fill_holes(s) if s.any() else s for s in dense]) & ~dense
    lab, _ = ndi.label(enclosed & (hu < cfg["lumen_hu"]) & lung, B3)
    opened = open_lung(lesion, hu, lung, cfg["open_lung_hu"], cfg["open_lung_erode"], cfg["open_lung_min_voxels"])
    feats = {}
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        top = sl[0].stop >= hu.shape[0] - 1
        sl = tuple(slice(max(0, s.start - 4), s.stop + 4) for s in sl)
        m = lab[sl] == i
        n = int(m.sum())
        if n < cfg["min_voxels"]:
            continue
        d = ndi.distance_transform_edt(~m)
        ring = (d > 0) & (d <= 2)
        zz, yy, xx = np.nonzero(m)
        ev = np.linalg.eigvalsh(np.cov(np.stack([zz, yy, xx]).astype(float)) + 1e-3 * np.eye(3))
        feats[i] = dict(n=n, w12=float((hu[sl][ring] > -500).mean()), open=float(opened[sl][m].mean()),
                        elong=float(np.sqrt(ev[-1] / ev[0])), top=bool(top), airway=bool(airways[sl][m].any()))
    return lab, feats


def accept(f, cfg):
    shape_ok = f["elong"] <= cfg["elong_max"] or (cfg["bronchus_test"] and not f["airway"])
    return (f["n"] >= cfg["min_voxels"] and f["w12"] >= cfg["wall_min"] and f["open"] <= cfg["open_max"]
            and not f["top"] and shape_ok)


def cavity_mask(core, hu, lung, airways, cfg):
    """cfg: the 'cavity' section of configs/segmentation.yaml. Returns a bool mask."""
    lesion = grow(core, hu, lung, cfg["lesion_hu"], cfg["lesion_iterations"])
    lab, feats = cavity_candidates(lesion, hu, lung, airways, cfg)
    keep = np.zeros(lab.max() + 1, bool)
    for i, f in feats.items():
        keep[i] = accept(f, cfg)
    m = ndi.binary_dilation(keep[lab], B3, mask=hu < cfg["lumen_hu"])
    if m.any():
        m = ndi.binary_dilation(m, B3, iterations=cfg["rim_iterations"], mask=hu < cfg["rim_hu"])
    return m
