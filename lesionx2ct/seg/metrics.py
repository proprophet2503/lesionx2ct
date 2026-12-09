"""Segmentation metrics: voxel Dice and cavity detection (a cavity counts if it is at least 0.05 mL)."""
import numpy as np
from scipy import ndimage as ndi

from lesionx2ct.seg.candidates import B3


def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def cavity_scores(pred, ref, voxel_ml, min_ml=0.05):
    """Dice, and per-object detection: a reference cavity is found if any predicted voxel touches it, a predicted
    cavity is true if it touches a reference cavity. Objects are 26-connected components of at least min_ml."""
    lr, nr = ndi.label(ref, B3)
    lp, npred = ndi.label(pred, B3)
    sr = np.bincount(lr.ravel())[1:] * voxel_ml
    sp = np.bincount(lp.ravel())[1:] * voxel_ml
    r_ok = np.flatnonzero(sr >= min_ml) + 1
    p_ok = np.flatnonzero(sp >= min_ml) + 1
    hit_r = np.isin(r_ok, np.unique(lr[pred & (lr > 0)]))
    hit_p = np.isin(p_ok, np.unique(lp[ref & (lp > 0)]))
    return dict(dice=dice(pred, ref), ref_lesions=len(r_ok), ref_hit=int(hit_r.sum()), pred_lesions=len(p_ok),
                pred_hit=int(hit_p.sum()))
