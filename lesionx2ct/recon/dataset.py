"""Training and evaluation data for the reconstruction.

Each subject is <data_dir>/h5/<subject>.h5 with dataset 'ct' = clip(HU + 1024, 0, 2500) as uint16 on a cube grid
(256^3 by default, written by lesionx2ct.data.ct_to_hdf5). The loader reproduces the preprocessing of the paper:
  flip along the stored first axis (flip_axes [0]: head up, heart on the image right, the orientation the pretrained
  LIDC-IDRI models expect), linear zoom to the model grid (128^3), clip to [0, 2500], divide by 2500 (rounded to 6
  decimals), and in training a left-right mirror with probability 0.5 applied to the CT and its lung mask.
Lung masks (for the dense-tissue prior) are <data_dir>/lung/<subject>.npy, bool, on the model grid and already in
model orientation (lesionx2ct.data.lung_mask computes them from this same loader).
"""
import os

import h5py
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from lesionx2ct.utils import read_list


def h5_path(data_dir, subject):
    return os.path.join(data_dir, "h5", f"{subject}.h5")


def load_model_volume(data_dir, subject, size, flip_axes=(0,)):
    """Model-space volume in [0, 1], float32, shape (size, size, size)."""
    with h5py.File(h5_path(data_dir, subject), "r") as f:
        ct = f["ct"][()].astype(np.float32)
    if flip_axes:
        ct = np.flip(ct, axis=tuple(flip_axes)).copy()
    if ct.shape != (size,) * 3:
        ct = ndimage.zoom(ct, np.array((size,) * 3, np.float32) / np.array(ct.shape, np.float32), order=1)
    return np.round(np.clip(ct, 0, 2500) / 2500.0, 6).astype(np.float32)


class CTDataset(Dataset):
    def __init__(self, data_dir, subjects, size, flip_axes=(0,), mirror_p=0.0, lung_dir=None):
        self.data_dir, self.size, self.flip_axes = data_dir, int(size), tuple(flip_axes)
        self.items = read_list(subjects) if isinstance(subjects, str) else list(subjects)
        if not self.items:
            raise ValueError(f"no subjects in {subjects}")
        self.mirror_p, self.lung_dir = float(mirror_p), lung_dir
        missing = [s for s in self.items if not os.path.isfile(h5_path(data_dir, s))]
        if missing:
            raise FileNotFoundError(f"{len(missing)} subjects have no HDF5 file, for example {h5_path(data_dir, missing[0])}")
        if lung_dir:
            missing = [s for s in self.items if not os.path.isfile(os.path.join(lung_dir, f"{s}.npy"))]
            if missing:
                raise FileNotFoundError(f"{len(missing)} subjects have no lung mask in {lung_dir} (run prepare_data)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name = self.items[i]
        ct = load_model_volume(self.data_dir, name, self.size, self.flip_axes)
        mirror = self.mirror_p > 0 and torch.rand(1).item() < self.mirror_p
        if mirror:
            ct = np.flip(ct, axis=2).copy()
        out = {"data": torch.from_numpy(ct)[None], "name": name}
        if self.lung_dir:
            lm = np.load(os.path.join(self.lung_dir, f"{name}.npy")).astype(np.float32)
            if lm.shape != ct.shape:
                raise ValueError(f"{name}: lung mask {lm.shape} does not match the model grid {ct.shape}")
            out["lm"] = torch.from_numpy(np.flip(lm, axis=2).copy() if mirror else lm)[None]
        return out
