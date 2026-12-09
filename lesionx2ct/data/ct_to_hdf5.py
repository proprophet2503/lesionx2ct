"""Convert chest CTs to the HDF5 cubes used for training (paper, Section IV-A).

  python -m lesionx2ct.data.ct_to_hdf5 --data-dir DATA [--workers 3]

Input: <data-dir>/ct/<subject>.nii.gz (HU) or <data-dir>/ct/<subject>/ (a DICOM series folder).
Output: <data-dir>/h5/<subject>.h5 with dataset 'ct' = clip(HU + 1024, 0, 2500), uint16, 256^3; and
<data-dir>/qc.csv with one row per subject.

Steps, following the geometry of DVG-Diffusion's pretrained LIDC-IDRI models (X2CT-GAN convention):
  1. orient to LPS and resample to 1 mm isotropic (linear, outside = -1024 HU)
  2. cube centre: y and x from the body box, z from the middle of the slices whose lung area is > 5 % of the
     largest (so the apices are not cut)
  3. crop or pad a 320 mm cube, zoom to 256^3 (1.25 mm voxels), clip HU + 1024 to [0, 2500]
  4. QC with a coarse lung mask: the lungs must not be cut, neither by the cube (lung area in an end slice of the cube
     > 5 % of the largest slice, or an in-plane margin <= 2 voxels) nor by the scan itself (lung area in the first or
     last lung slice > 5 %). With --on-cut enlarge (default, as in the paper) a subject cut by the cube gets a second
     try: the cube is centred on the lung box and its side grows from 320 mm in 20 mm steps up to 480 mm until the lungs fit (voxel =
     side / 256). Subjects whose lungs are cut by the scan, or still cut at 480 mm, are excluded. --on-cut exclude
     skips the second try, --on-cut keep writes every subject and only flags it in qc.csv.
     The paper also removed a few subjects after a visual check of their DRRs (cubes dominated by the abdomen).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

CUBE_MM, OUT_SIZE, HU_OFFSET, MAX_VAL = 320, 256, 1024, 2500
MAX_CUBE_MM, CUBE_STEP_MM = 480, 20


def resample_iso(img, spacing=1.0):
    img = sitk.DICOMOrient(img, "LPS")
    sp, sz = np.array(img.GetSpacing()), np.array(img.GetSize())
    new = np.round(sz * sp / spacing).astype(int).tolist()
    return sitk.Resample(img, new, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (spacing,) * 3,
                         img.GetDirection(), -1024, sitk.sitkFloat32)


def outside_air(low):
    """Air components that touch the border of an axial slice (2D connectivity within each slice)."""
    st = np.zeros((3, 3, 3), bool)
    st[1] = ndimage.generate_binary_structure(2, 1)
    lab, n = ndimage.label(low, structure=st)
    side = np.zeros(n + 1, bool)
    side[np.concatenate([lab[:, [0, -1]].ravel(), lab[:, :, [0, -1]].ravel()])] = True
    side[0] = False
    return side[lab]


def qc_lung_mask(hu):
    """Coarse lung mask for centring and QC only: air < -400 HU that is not outside air, <= 3 largest components."""
    low = hu < -400
    lab, n = ndimage.label(low & ~outside_air(low))
    if n == 0:
        return np.zeros(hu.shape, bool)
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.zeros(n + 1, bool)
    keep[[i + 1 for i in np.argsort(sizes)[::-1][:3] if sizes[i] > 0.02 * sizes.max()]] = True
    return keep[lab]


def body_center(arr):
    """y and x centre of the largest body component (> -500 HU), on a 2x subsampled grid."""
    body = ndimage.binary_opening(arr[::2, ::2, ::2] > -500, iterations=2)
    lab, n = ndimage.label(body)
    if n == 0:
        return np.array(arr.shape) // 2
    sizes = ndimage.sum(body, lab, range(1, n + 1))
    _, yy, xx = np.nonzero(lab == (np.argmax(sizes) + 1))
    return np.array([arr.shape[0] // 2, yy.min() + yy.max(), xx.min() + xx.max()])


def cube_center(arr):
    c = body_center(arr)
    area = qc_lung_mask(arr[::2, ::2, ::2]).sum(axis=(1, 2))
    if area.max() > 0:
        zs = np.nonzero(area > 0.05 * area.max())[0] * 2
        c[0] = (zs.min() + zs.max()) // 2
    return c


def lung_box_center(arr):
    m = qc_lung_mask(arr[::2, ::2, ::2])
    area = m.sum(axis=(1, 2))
    zs = np.nonzero(area > 0.05 * area.max())[0]
    ys, xs = np.nonzero(m.any(axis=(0, 2)))[0], np.nonzero(m.any(axis=(0, 1)))[0]
    cut_by_scan = max(area[0], area[-1]) > 0.05 * area.max()
    return np.array([zs.min() + zs.max(), ys.min() + ys.max(), xs.min() + xs.max()]), cut_by_scan


def crop_cube(arr, center, size, fill=-1024):
    out = np.full((size,) * 3, fill, dtype=arr.dtype)
    src, dst = [], []
    for c, dim in zip(center, arr.shape):
        lo = int(c) - size // 2
        s0, s1 = max(lo, 0), min(lo + size, dim)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s1 - lo))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def qc(cube_hu, voxel_mm):
    m = qc_lung_mask(cube_hu)
    if not m.any():
        return dict(lung_volume_l=0.0, cut=True, cut_by_cube=False, lungs_cut_by_scan=False)
    area = m.sum(axis=(1, 2))
    idx = [np.nonzero(m.any(axis=tuple(b for b in range(3) if b != a)))[0] for a in (1, 2)]
    n = cube_hu.shape[1]
    margin = min(min(i.min(), n - 1 - i.max()) for i in idx)
    zs = np.nonzero(area)[0]
    r = dict(lung_volume_l=round(m.sum() * voxel_mm ** 3 / 1e6, 2),
             lung_frac_cube_bottom=round(area[0] / area.max(), 3), lung_frac_cube_top=round(area[-1] / area.max(), 3),
             lung_frac_first=round(area[zs[0]] / area.max(), 3), lung_frac_last=round(area[zs[-1]] / area.max(), 3),
             lung_margin_xy_mm=round(margin * voxel_mm, 2))
    r["cut_by_cube"] = bool(r["lung_frac_cube_bottom"] > 0.05 or r["lung_frac_cube_top"] > 0.05 or margin <= 2)
    r["cut"] = bool(r["cut_by_cube"] or r["lung_frac_first"] > 0.05 or r["lung_frac_last"] > 0.05)
    return r


def to_cube(arr, center, side_mm, out_size):
    a = ndimage.zoom(crop_cube(arr, center, side_mm), out_size / side_mm, order=1)
    return a, qc(a, side_mm / out_size)


def convert(img, on_cut="enlarge", cube_mm=CUBE_MM, out_size=OUT_SIZE):
    """SimpleITK CT in HU -> (uint16 cube, or None if excluded; qc dict)."""
    arr = sitk.GetArrayFromImage(resample_iso(img))  # (z, y, x), z inferior to superior
    cube, q = to_cube(arr, cube_center(arr), cube_mm, out_size)
    q.update(cube_mm=cube_mm)
    if q["cut"] and on_cut == "enlarge" and q["lung_volume_l"] > 0:
        c, cut_by_scan = lung_box_center(arr)
        q["lungs_cut_by_scan"] = bool(cut_by_scan)
        if not cut_by_scan:
            for side in range(cube_mm, max(MAX_CUBE_MM, cube_mm) + 1, CUBE_STEP_MM):
                cube, q2 = to_cube(arr, c, side, out_size)
                if not q2["cut_by_cube"]:
                    break
            q = {**q2, "cube_mm": side, "lungs_cut_by_scan": False, "cut": q2["cut_by_cube"]}
    if q["cut"] and on_cut != "keep":
        return None, q
    return np.clip(cube + HU_OFFSET, 0, MAX_VAL).astype(np.uint16), q


def read_ct(path):
    if os.path.isdir(path):
        r = sitk.ImageSeriesReader()
        r.SetFileNames(r.GetGDCMSeriesFileNames(path))
        return r.Execute()
    return sitk.ReadImage(path)


def write_h5(path, ct):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path + ".tmp", "w") as f:
        f.create_dataset("ct", data=ct, compression="lzf")
    os.replace(path + ".tmp", path)


def strip_extension(entry):
    for ext in (".nii.gz", ".nii", ".mha", ".nrrd"):
        if entry.endswith(ext):
            return entry[: -len(ext)]
    return entry


def process(job):
    src, out, name, on_cut, cube_mm, out_size = job
    row = dict(subject=name)
    try:
        ct, q = convert(read_ct(src), on_cut, cube_mm, out_size)
        row.update(q)
        if ct is None:
            row["status"] = "excluded: lungs cut" + (" by the scan" if q.get("lungs_cut_by_scan") else "")
        else:
            write_h5(out, ct)
            row["status"] = "ok"
    except Exception as e:  # one broken scan must not stop the batch
        row["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"
    print(f"{name}: {row['status']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--on-cut", choices=["enlarge", "exclude", "keep"], default="enlarge")
    ap.add_argument("--cube-mm", type=int, default=CUBE_MM, help="side of the CT cube (paper: 320 mm)")
    ap.add_argument("--out-size", type=int, default=OUT_SIZE, help="stored grid size (paper: 256)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src_dir = os.path.join(a.data_dir, "ct")
    jobs = []
    for entry in sorted(os.listdir(src_dir)):
        name = strip_extension(entry)
        out = os.path.join(a.data_dir, "h5", f"{name}.h5")
        if os.path.exists(out) and not a.overwrite:
            continue
        jobs.append((os.path.join(src_dir, entry), out, name, a.on_cut, a.cube_mm, a.out_size))
    print(f"{len(jobs)} CTs to convert", flush=True)
    with ProcessPoolExecutor(max(1, a.workers)) as pool:
        rows = list(pool.map(process, jobs))
    qc_path = os.path.join(a.data_dir, "qc.csv")
    old = pd.read_csv(qc_path) if os.path.exists(qc_path) else pd.DataFrame(columns=["subject"])
    new = pd.DataFrame(rows)
    df = pd.concat([old[~old.subject.isin(new.subject)], new], ignore_index=True) if len(new) else old
    df.to_csv(qc_path, index=False)
    print(f"done: {int((new.status == 'ok').sum()) if len(new) else 0} written, qc in {qc_path}", flush=True)


if __name__ == "__main__":
    main()
