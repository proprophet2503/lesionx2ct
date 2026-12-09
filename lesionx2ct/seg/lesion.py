"""Lesion branch (label 1), paper Section III-E, stages 2 and 3.

Stage 2, exclusion rules on the grown candidates (dense core grown k voxels into HU > t_halo):
  keep voxels deeper than 3 voxels inside the repaired lung, outside the airway walls, outside the cavity mask,
  outside vessels unless protected (vessel voxels are removed only outside the opened dense core dilated by 2 voxels,
  "soft vessels"), and farther than d mm from liver, spleen or stomach (diaphragm rule).
Stage 3, a component filter: each 26-connected candidate component gets 13 features, a gradient-boosted classifier
scores it, and components with probability >= tau (or within 2 mm of a cavity) are kept (lesionx2ct.seg.filter).
"""
import itertools

import numpy as np
from scipy import ndimage as ndi

from lesionx2ct.seg.anatomy import LOBES
from lesionx2ct.seg.candidates import B3, grow

FEATURES = ["log_volume_ml", "mean_hu", "frac_above_m300", "frac_vessel", "frac_protected", "frac_upper_lobe",
            "frac_lower_lobe", "frac_pleura", "z_position", "y_position", "elongation", "dist_diaphragm_mm",
            "dist_cavity_mm"]
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURES)}


def normalized_axis(lung, axis, flip):
    """Position along one axis normalized to the lung extent, 0 at the first lung slice, 1 at the last."""
    idx = np.flatnonzero(lung.any(axis=tuple(i for i in range(3) if i != axis)))
    if len(idx) == 0:
        return np.zeros(lung.shape[axis])
    v = (np.arange(lung.shape[axis]) - idx[0]) / max(idx[-1] - idx[0], 1)
    return (1 - v) if flip else v


def lesion_maps(case, cavity):
    """Per-case maps used by the exclusion rules and the features. case: dict from lesionx2ct.seg.segment.load_case
    with hu, lung, core, spacing (z, y, x), direction (3x3) and anatomy masks."""
    a, lung, sp = case["anatomy"], case["lung"], case["spacing"]
    lobe = np.zeros(lung.shape, np.uint8)
    for i, name in enumerate(LOBES):
        lobe[a[name] & (lobe == 0)] = i + 1  # 1 upper right, 2 middle right, 3 lower right, 4 upper left, 5 lower left
    organ = a["liver"] | a["spleen"] | a["stomach"]
    vessel = a["lung_arteries"] | a["lung_veins"]
    dist = lambda m: (ndi.distance_transform_edt(~m, sampling=sp).astype(np.float32) if m.any()  # noqa: E731
                      else np.full(lung.shape, 999.0, np.float32))
    direction = case["direction"]
    return dict(
        lobe=lobe, vessel=vessel, airway_wall=a["lung_airways_wall"], dist_diaphragm=dist(organ),
        dist_cavity=dist(cavity), cavity=cavity,
        inner=ndi.distance_transform_edt(lung) > 3,
        protected=ndi.binary_dilation(ndi.binary_opening(case["core"] & ~vessel), iterations=2),
        pleura=ndi.distance_transform_edt(lung, sampling=sp) <= 5,
        z_pos=normalized_axis(lung, 0, direction[2, 2] < 0), y_pos=normalized_axis(lung, 1, direction[1, 1] < 0))


def candidates(case, maps, cfg):
    """cfg: dict with halo_hu, halo_iterations, diaphragm_mm."""
    c = grow(case["core"], case["hu"], case["lung"], cfg["halo_hu"], cfg["halo_iterations"])
    return (c & maps["inner"] & ~maps["airway_wall"] & ~maps["cavity"] & ~(maps["vessel"] & ~maps["protected"])
            & (maps["dist_diaphragm"] > cfg["diaphragm_mm"]))


def label_components(cand, lobe, split_lobes=False):
    """26-connected components; with split_lobes, components are cut at the TotalSegmentator lobe borders."""
    if not split_lobes:
        return ndi.label(cand, B3)
    lab, n = np.zeros(cand.shape, np.int32), 0
    for i in range(6):  # 0 = lung outside every lobe mask
        l, m = ndi.label(cand & (lobe == i), B3)
        lab[l > 0] = l[l > 0] + n
        n += m
    return lab, n


def component_features(case, maps, cand, gt=None, split_lobes=False):
    """Returns (label image, features (n, 13), voxel counts (n,), voxels inside the reference lesion (n,) or None)."""
    lab, n = label_components(cand, maps["lobe"], split_lobes)
    if n == 0:
        return lab, np.zeros((0, len(FEATURES)), np.float32), np.zeros(0), (np.zeros(0) if gt is not None else None)
    idx = np.flatnonzero(lab)
    lv = lab.ravel()[idx] - 1
    cnt = np.bincount(lv, minlength=n).astype(float)
    mean = lambda v: np.bincount(lv, weights=v, minlength=n) / cnt  # noqa: E731
    zz, yy, xx = np.unravel_index(idx, cand.shape)
    hu = case["hu"].ravel()[idx]
    lobe = maps["lobe"].ravel()[idx]
    sp = case["spacing"]
    q = (zz * sp[0], yy * sp[1], xx * sp[2])
    mu = [mean(a) for a in q]
    cov = np.zeros((n, 3, 3))
    for i, j in itertools.combinations_with_replacement(range(3), 2):
        cov[:, i, j] = cov[:, j, i] = mean(q[i] * q[j]) - mu[i] * mu[j]
    ev = np.linalg.eigvalsh(cov + 1e-3 * np.eye(3))
    dmin = {}
    for name in ("dist_diaphragm", "dist_cavity"):
        m = np.full(n, np.inf)
        np.minimum.at(m, lv, maps[name].ravel()[idx])
        dmin[name] = np.minimum(m, 60)
    X = np.stack([np.log(cnt * case["voxel_ml"]), mean(hu), mean(hu > -300), mean(maps["vessel"].ravel()[idx]),
                  mean(maps["protected"].ravel()[idx]), mean(np.isin(lobe, (1, 4))), mean(np.isin(lobe, (3, 5))),
                  mean(maps["pleura"].ravel()[idx]), mean(maps["z_pos"][zz]), mean(maps["y_pos"][yy]),
                  np.sqrt(np.maximum(ev[:, -1], 1e-6) / np.maximum(ev[:, 0], 1e-6)), dmin["dist_diaphragm"],
                  dmin["dist_cavity"]], 1).astype(np.float32)
    tp = np.bincount(lv, weights=(gt.ravel()[idx] > 0), minlength=n) if gt is not None else None
    return lab, X, cnt, tp
