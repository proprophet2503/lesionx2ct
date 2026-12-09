"""Coarse threshold masks (NumPy and SciPy only), used to restrict metrics and for QC. Not annotations."""
import numpy as np
from scipy import ndimage


def body_and_lung(hu):
    """Outside air = components below -400 HU that touch the border of an axial slice (2D connectivity, so the lungs
    are not joined to the outside through the trachea). Body = everything else. Lung = the inner air, at most the
    three largest 3D components (each > 2 % of the largest)."""
    low = hu < -400
    st = np.zeros((3, 3, 3), bool)
    st[1] = ndimage.generate_binary_structure(2, 1)
    lab, n = ndimage.label(low, structure=st)
    touches = np.zeros(n + 1, bool)
    touches[np.concatenate([lab[:, [0, -1]].ravel(), lab[:, :, [0, -1]].ravel()])] = True
    touches[0] = False
    outside = touches[lab]
    lab, n = ndimage.label(low & ~outside)
    if n == 0:
        return ~outside, np.zeros(hu.shape, bool)
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.zeros(n + 1, bool)
    keep[[i + 1 for i in np.argsort(sizes)[::-1][:3] if sizes[i] > 0.02 * sizes.max()]] = True
    return ~outside, keep[lab]
