"""Segment TB lesions and cavities in one chest CT.

  python -m lesionx2ct.seg.segment --ct CT.nii.gz --model RUN/seg_model.pkl --out labels.nii.gz \
      [--anatomy totalsegmentator|dir|none] [--anatomy-dir DIR] [--lung lungmask|threshold|FILE]

Output: a label map on the grid of the input CT (0 background, 1 lesion, 2 cavity), uint8 NIfTI.

The method works on an isotropic grid of working_spacing_mm (1.25 mm, the grid of the annotated CTs): other CTs are
resampled to it (linear) and the labels are resampled back (nearest neighbour). TotalSegmentator runs on the working
grid so that its masks align.
"""
import argparse
import os
import pickle
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from lesionx2ct.seg import filter as comp_filter
from lesionx2ct.seg.anatomy import load_anatomy, prepare_anatomy
from lesionx2ct.seg.candidates import dense_core, repair_lung_mask
from lesionx2ct.seg.cavity import cavity_mask
from lesionx2ct.seg.lesion import candidates, component_features, lesion_maps
from lesionx2ct.utils import log

MODEL_FORMAT = "lesionx2ct-seg-1"


# ------------------------------------------------------------------------------------------------ images
def read_ct(path):
    """A NIfTI/MHA/NRRD file or a DICOM series folder."""
    if os.path.isdir(path):
        r = sitk.ImageSeriesReader()
        files = r.GetGDCMSeriesFileNames(path)
        if not files:
            raise ValueError(f"no DICOM series in {path}")
        r.SetFileNames(files)
        return r.Execute()
    return sitk.ReadImage(path)


def needs_resampling(img, spacing_mm, tol=0.01):
    return any(abs(s - spacing_mm) > tol * spacing_mm for s in img.GetSpacing())


def resample(img, spacing_mm=None, reference=None, nearest=False, default=-1024):
    """To isotropic spacing_mm (same origin and direction, covering the same extent) or onto a reference grid."""
    f = sitk.ResampleImageFilter()
    if reference is not None:
        f.SetReferenceImage(reference)
    else:
        size = [max(1, int(round(n * s / spacing_mm))) for n, s in zip(img.GetSize(), img.GetSpacing())]
        f.SetOutputSpacing((spacing_mm,) * 3)
        f.SetSize(size)
        f.SetOutputOrigin(img.GetOrigin())
        f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear)
    f.SetDefaultPixelValue(default)
    return f.Execute(img)


def lung_mask_for(img, hu, lung):
    """lung: 'lungmask', 'threshold' or the path of a mask on the same grid as img."""
    if lung == "lungmask":
        from lesionx2ct.data.lung_mask import lungmask_image
        return lungmask_image(img)
    if lung == "threshold":
        from lesionx2ct.data.lung_mask import threshold_lung
        return threshold_lung(hu)
    m = sitk.ReadImage(lung)
    if m.GetSize() != img.GetSize():
        m = resample(m, reference=img, nearest=True, default=0)
    return sitk.GetArrayFromImage(m) > 0


# ------------------------------------------------------------------------------------------------ case
def load_case(img, lung_raw, anatomy, cfg):
    """All per-case inputs on the working grid. img: SimpleITK CT in HU, lung_raw: bool lung mask."""
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    lung = repair_lung_mask(lung_raw)
    spacing = np.array(img.GetSpacing())[::-1]
    core = dense_core(hu, lung, float(np.mean(spacing)), cfg["core"])
    return dict(hu=hu, lung=lung, core=core, spacing=spacing, voxel_ml=float(np.prod(spacing)) / 1000,
                direction=np.array(img.GetDirection()).reshape(3, 3), anatomy=anatomy)


def case_cavity(case, cfg):
    airways = ndi.binary_dilation(case["anatomy"]["lung_airways"], iterations=cfg["cavity"]["airway_dilation"])
    return cavity_mask(case["core"], case["hu"], case["lung"], airways, cfg["cavity"])


def label_map(case, cav, model):
    maps = lesion_maps(case, cav)
    les = model["lesion"]
    lab, X, n, _ = component_features(case, maps, candidates(case, maps, les), split_lobes=les["split_lobes"])
    keep = comp_filter.keep_components(X, comp_filter.predict(model["classifier"], X), model["tau"])
    out = np.zeros(case["hu"].shape, np.uint8)
    out[np.concatenate([[False], keep])[lab]] = 1
    out[cav] = 2  # cavity last: it overwrites label 1
    return out


def load_model(path):
    with open(path, "rb") as f:
        model = pickle.load(f)
    if not isinstance(model, dict) or model.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path} is not a LesionX2CT segmentation model")
    return model


def segment_image(img, model, anatomy_backend="totalsegmentator", anatomy_dir=None, lung="lungmask",
                  device="gpu", work_dir=None):
    """Returns the label map as a SimpleITK image on the grid of img."""
    cfg = model["config"]
    sp = float(cfg["working_spacing_mm"])
    work = resample(img, sp) if needs_resampling(img, sp) else img
    work = sitk.Cast(work, sitk.sitkFloat32)
    hu = sitk.GetArrayFromImage(work)
    lung_raw = lung_mask_for(work, hu, lung)
    if not lung_raw.any():
        log("warning: empty lung mask, writing an empty label map")
        out = np.zeros(hu.shape, np.uint8)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wd = work_dir or tmp
            if anatomy_backend == "totalsegmentator":
                os.makedirs(wd, exist_ok=True)
                ct_path = os.path.join(wd, "ct_working.nii.gz")
                sitk.WriteImage(sitk.Cast(work, sitk.sitkInt16), ct_path, True)
            else:
                ct_path = None
            folder = prepare_anatomy(ct_path, anatomy_backend, wd, device, anatomy_dir)
            anatomy = load_anatomy(folder, hu.shape)
        case = load_case(work, lung_raw, anatomy, cfg)
        out = label_map(case, case_cavity(case, cfg), model)
    lab = sitk.GetImageFromArray(out)
    lab.CopyInformation(work)
    if work.GetSize() != img.GetSize() or work.GetSpacing() != img.GetSpacing():
        lab = resample(lab, reference=img, nearest=True, default=0)
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct", required=True, help="CT in HU: NIfTI file or DICOM folder")
    ap.add_argument("--model", required=True, help="segmentation model written by lesionx2ct.seg.train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anatomy", default=None, help="totalsegmentator | dir | none (default: from the model config)")
    ap.add_argument("--anatomy-dir", help="folder with TotalSegmentator masks (backend dir), or where to keep them")
    ap.add_argument("--lung", default=None, help="lungmask | threshold | path of a lung mask NIfTI")
    ap.add_argument("--device", default=None, help="TotalSegmentator device: gpu | cpu")
    a = ap.parse_args()
    model = load_model(a.model)
    cfg = model["config"]
    backend = a.anatomy or cfg["anatomy"]["backend"]
    img = read_ct(a.ct)
    work_dir = a.anatomy_dir if backend == "totalsegmentator" else None
    lab = segment_image(img, model, backend, a.anatomy_dir, a.lung or cfg["lung"]["backend"],
                        a.device or cfg["anatomy"]["device"], work_dir)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sitk.WriteImage(sitk.Cast(lab, sitk.sitkUInt8), a.out, True)
    arr = sitk.GetArrayFromImage(lab)
    vml = float(np.prod(img.GetSpacing())) / 1000
    log(f"wrote {a.out}: lesion {(arr == 1).sum() * vml:.1f} mL, cavity {(arr == 2).sum() * vml:.2f} mL")


if __name__ == "__main__":
    main()
