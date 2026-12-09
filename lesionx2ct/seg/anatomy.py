"""Pretrained anatomy from TotalSegmentator (Wasserthal et al., 2023), used without fine-tuning.

Task `total` (roi subset): the five lung lobes, liver, spleen and stomach.
Task `lung_vessels`: pulmonary arteries, veins, airways and airway walls.

Backends:
  totalsegmentator  run TotalSegmentator on the CT (GPU recommended, about 1.5 min per case on a laptop GPU)
  dir               read masks that already exist (any folder holding the NIfTI files below, also in subfolders)
  none              no anatomy: no lobes, organs, vessels or airways (rules that need them do nothing). For tests and
                    for running the pipeline without TotalSegmentator; results then differ from the paper.
"""
import os
import shutil
import subprocess

import numpy as np
import SimpleITK as sitk

LOBES = ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
         "lung_upper_lobe_left", "lung_lower_lobe_left"]
ORGANS = ["liver", "spleen", "stomach"]
VESSELS = {"arteries": "lung_arteries", "veins": "lung_veins", "airways": "lung_airways",
           "airway_wall": "lung_airways_wall"}
ALL_FILES = LOBES + ORGANS + list(VESSELS.values())


def run_totalsegmentator(ct_path, out_dir, device="gpu", executable=None):
    """Write <out_dir>/total/*.nii.gz and <out_dir>/lung_vessels/*.nii.gz (skips tasks whose files exist)."""
    exe = executable or shutil.which("TotalSegmentator")
    if not exe:
        raise RuntimeError("TotalSegmentator not found: install the segmentation environment (scripts/setup_env.sh)")
    jobs = [("total", ["-ta", "total", "--roi_subset", *LOBES, *ORGANS], LOBES + ORGANS),
            ("lung_vessels", ["-ta", "lung_vessels"], list(VESSELS.values()))]
    for sub, args, files in jobs:
        d = os.path.join(out_dir, sub)
        if all(os.path.exists(os.path.join(d, f + ".nii.gz")) for f in files):
            continue
        os.makedirs(d, exist_ok=True)
        cmd = [exe, "-i", ct_path, "-o", d, *args, "--device", device]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def _find(anatomy_dir, name):
    for root, _, files in os.walk(anatomy_dir):
        if name + ".nii.gz" in files:
            return os.path.join(root, name + ".nii.gz")
    return None


def load_anatomy(anatomy_dir, shape):
    """Dict of bool masks (z, y, x) on the CT grid. anatomy_dir None = backend 'none' (all empty)."""
    out = {}
    for name in ALL_FILES:
        p = _find(anatomy_dir, name) if anatomy_dir else None
        if p is None:
            if anatomy_dir:
                print(f"warning: {name}.nii.gz not found in {anatomy_dir}; treated as empty", flush=True)
            out[name] = np.zeros(shape, bool)
            continue
        m = sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0
        if m.shape != tuple(shape):
            raise ValueError(f"{p}: shape {m.shape} does not match the CT {tuple(shape)}")
        out[name] = m
    return out


def prepare_anatomy(ct_path, backend, work_dir, device="gpu", anatomy_dir=None):
    """Return the folder to read anatomy from (or None for backend 'none')."""
    if backend == "none":
        return None
    if backend == "dir":
        if not anatomy_dir or not os.path.isdir(anatomy_dir):
            raise ValueError("anatomy backend 'dir' needs an existing anatomy folder")
        return anatomy_dir
    if backend == "totalsegmentator":
        run_totalsegmentator(ct_path, work_dir, device)
        return work_dir
    raise ValueError(f"unknown anatomy backend '{backend}' (totalsegmentator | dir | none)")
