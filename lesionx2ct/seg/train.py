"""Train the segmentation (lesion component filter) and evaluate it with nested leave-one-case-out (LOCO).

  python -m lesionx2ct.seg.train --config configs/segmentation.yaml --data-dir SEG_DATA --out-dir RUNS/seg --seed 0

Data: one folder per annotated case, <data-dir>/<case>/ct.nii.gz (HU) and <data-dir>/<case>/label.nii.gz (0 background,
1 lesion, 2 cavity, same grid). Optional per case: lung.nii.gz (a lung mask to use instead of LungMask) and anatomy/
(TotalSegmentator masks, used with --anatomy dir).

Procedure (paper, Section III-E and IV-D): the cavity branch has fixed rules. For the lesion branch, every
configuration of the search grid (halo depth, diaphragm distance, lobe split) is scored by LOCO: for each held-out
case, tau and the classifier are fitted on the other cases. Nested LOCO then picks, for each held-out case, the
configuration with the best mean Dice on the other cases, and reports the Dice of the held-out case: that is the
number in the paper. The final model uses the configuration with the best LOCO Dice over all cases, with tau and the
classifier fitted on all cases.

Outputs in --out-dir: seg_model.pkl (+ seg_model.json, human-readable), loco.csv (per case), loco_summary.txt,
and cache/ (per-case features, so reruns are fast; contains no images).
"""
import argparse
import itertools
import json
import os
import pickle
import platform

import numpy as np
import pandas as pd
import SimpleITK as sitk
import sklearn

from lesionx2ct.seg import filter as comp_filter
from lesionx2ct.seg.anatomy import load_anatomy, prepare_anatomy
from lesionx2ct.seg.lesion import FEATURES, candidates, component_features, lesion_maps
from lesionx2ct.seg.metrics import cavity_scores
from lesionx2ct.seg.segment import (MODEL_FORMAT, case_cavity, load_case, lung_mask_for, needs_resampling, read_ct,
                                    resample)
from lesionx2ct.utils import load_config, log, read_list, save_config

GRID_KEYS = ("halo_hu", "halo_iterations", "diaphragm_mm", "split_lobes")


def grid(cfg):
    s = cfg["search"]
    if not s["enabled"]:
        return [tuple(cfg["lesion"][k] for k in GRID_KEYS)]
    return list(itertools.product(*(s[k] for k in GRID_KEYS)))


def list_cases(data_dir, cases_file=None):
    if cases_file:
        return read_list(cases_file)
    return sorted(d for d in os.listdir(data_dir)
                  if os.path.isfile(os.path.join(data_dir, d, "ct.nii.gz"))
                  and os.path.isfile(os.path.join(data_dir, d, "label.nii.gz")))


def case_features(data_dir, name, cfg, keys, anatomy_backend, out_dir, device):
    """Features of every candidate configuration for one case (no images are kept)."""
    d = os.path.join(data_dir, name)
    img = read_ct(os.path.join(d, "ct.nii.gz"))
    ref = sitk.ReadImage(os.path.join(d, "label.nii.gz"))
    sp = float(cfg["working_spacing_mm"])
    if needs_resampling(img, sp):
        img = resample(img, sp)
        ref = resample(ref, reference=img, nearest=True, default=0)
    img = sitk.Cast(img, sitk.sitkFloat32)
    hu = sitk.GetArrayFromImage(img)
    gt = sitk.GetArrayFromImage(ref).astype(np.uint8)
    if gt.shape != hu.shape:
        raise ValueError(f"{name}: label grid {gt.shape} does not match the CT {hu.shape}")
    if not set(np.unique(gt).tolist()) <= {0, 1, 2}:
        raise ValueError(f"{name}: label.nii.gz must contain only 0, 1 and 2")
    lung_file = os.path.join(d, "lung.nii.gz")
    lung = lung_mask_for(img, hu, lung_file if os.path.exists(lung_file) else cfg["lung"]["backend"])
    work = os.path.join(out_dir, "anatomy", name)
    ct_path = None
    if anatomy_backend == "totalsegmentator":
        os.makedirs(work, exist_ok=True)
        ct_path = os.path.join(work, "ct_working.nii.gz")
        if not os.path.exists(ct_path):
            sitk.WriteImage(sitk.Cast(img, sitk.sitkInt16), ct_path, True)
    folder = prepare_anatomy(ct_path, anatomy_backend, work, device, os.path.join(d, "anatomy"))
    case = load_case(img, lung, load_anatomy(folder, hu.shape), cfg)
    cav = case_cavity(case, cfg)
    G = gt > 0
    out = dict(ref_voxels=int(G.sum()), cavity_n=int(cav.sum()), cavity_tp=int((cav & G).sum()),
               cavity=cavity_scores(cav, gt == 2, case["voxel_ml"], cfg["evaluation"]["min_cavity_ml"]),
               voxel_ml=case["voxel_ml"], configs={})
    maps = lesion_maps(case, cav)
    for key in keys:
        les = dict(zip(GRID_KEYS, key))
        _, X, n, tp = component_features(case, maps, candidates(case, maps, les), gt, les["split_lobes"])
        out["configs"][key] = dict(X=X, n=n, tp=tp, ref_voxels=out["ref_voxels"], cavity_n=out["cavity_n"],
                                   cavity_tp=out["cavity_tp"])
    return out


def nested_loco(data, names, keys, seed):
    """res[key][u] = kept components of held-out case u with tau and classifier fitted on the other cases."""
    res = {}
    for key in keys:
        cases = {k: data[k]["configs"][key] for k in names}
        res[key] = {}
        for u in names:
            tr = [k for k in names if k != u]
            tau = comp_filter.choose_tau(cases, tr, seed)
            model = comp_filter.fit(cases, tr, seed)
            X = cases[u]["X"]
            res[key][u] = comp_filter.keep_components(X, comp_filter.predict(model, X), tau)
        log(f"  {dict(zip(GRID_KEYS, key))}: LOCO Dice "
            f"{np.mean([comp_filter.case_dice(cases[u], res[key][u]) for u in names]):.3f}")
    dice = lambda key, u: comp_filter.case_dice(data[u]["configs"][key], res[key][u])  # noqa: E731
    rows = []
    for u in names:
        tr = [k for k in names if k != u]
        best = max(keys, key=lambda q: np.mean([dice(q, k) for k in tr])) if len(tr) else keys[0]
        c = data[u]["configs"][best]
        keep = res[best][u]
        tp = c["tp"][keep].sum() + c["cavity_tp"]
        cav = data[u]["cavity"]
        rows.append(dict(case=u, dice_lesion=dice(best, u), sensitivity=tp / max(c["ref_voxels"], 1),
                         precision=tp / max(c["n"][keep].sum() + c["cavity_n"], 1),
                         dice_cavity=cav["dice"] if cav["ref_lesions"] else np.nan,
                         cavities_ref=cav["ref_lesions"], cavities_found=cav["ref_hit"],
                         cavities_pred=cav["pred_lesions"], cavities_pred_true=cav["pred_hit"],
                         config=json.dumps(dict(zip(GRID_KEYS, best)))))
    final = max(keys, key=lambda q: np.mean([dice(q, k) for k in names]))
    return pd.DataFrame(rows), final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cases", help="text file with case folder names (default: every folder with ct and label)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0, help="seed of the gradient-boosting classifier (paper: 0, 1, 2)")
    ap.add_argument("--anatomy", default=None, help="totalsegmentator | dir | none (default: config)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    backend = a.anatomy or cfg["anatomy"]["backend"]
    os.makedirs(os.path.join(a.out_dir, "cache"), exist_ok=True)
    save_config(cfg, os.path.join(a.out_dir, "config.yaml"))
    names = list_cases(a.data_dir, a.cases)
    if len(names) < 3:
        raise SystemExit(f"need at least 3 annotated cases in {a.data_dir}, found {len(names)}")
    keys = grid(cfg)
    log(f"{len(names)} cases, {len(keys)} lesion configurations, anatomy {backend}, seed {a.seed}")

    data = {}
    for i, name in enumerate(names, 1):
        path = os.path.join(a.out_dir, "cache", f"{name}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                d = pickle.load(f)
            if all(k in d["configs"] for k in keys):
                data[name] = d
                continue
        d = case_features(a.data_dir, name, cfg, keys, backend, a.out_dir, cfg["anatomy"]["device"])
        with open(path + ".tmp", "wb") as f:
            pickle.dump(d, f)
        os.replace(path + ".tmp", path)
        data[name] = d
        log(f"{i}/{len(names)} {name}: reference {d['ref_voxels'] * d['voxel_ml']:.1f} mL, "
            f"cavity mask {d['cavity_n'] * d['voxel_ml']:.2f} mL")

    log("LOCO per configuration")
    df, final = nested_loco(data, names, keys, a.seed)
    df.to_csv(os.path.join(a.out_dir, "loco.csv"), index=False)
    cav = df[df.cavities_ref > 0]
    lines = [f"nested LOCO, {len(df)} cases, seed {a.seed}",
             f"lesion Dice (label > 0)   {df.dice_lesion.mean():.3f}",
             f"sensitivity / precision   {df.sensitivity.mean():.3f} / {df.precision.mean():.3f}",
             f"cavity Dice ({len(cav)} cases with cavities) {cav.dice_cavity.mean():.3f}" if len(cav) else
             "cavity Dice: no case with cavities",
             f"cavities found {int(df.cavities_found.sum())}/{int(df.cavities_ref.sum())}, "
             f"predicted cavities that are true {int(df.cavities_pred_true.sum())}/{int(df.cavities_pred.sum())}"]
    with open(os.path.join(a.out_dir, "loco_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log("\n" + df.drop(columns="config").round(3).to_string(index=False) + "\n" + "\n".join(lines))

    cases = {k: data[k]["configs"][final] for k in names}
    lesion = dict(zip(GRID_KEYS, final))
    model = dict(format=MODEL_FORMAT, config={**cfg, "lesion": lesion}, lesion=lesion,
                 tau=comp_filter.choose_tau(cases, names, a.seed), classifier=comp_filter.fit(cases, names, a.seed),
                 features=FEATURES, seed=a.seed, n_cases=len(names),
                 versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__))
    path = os.path.join(a.out_dir, "seg_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    meta = {k: v for k, v in model.items() if k != "classifier"}
    meta["classifier"] = type(model["classifier"]).__name__
    with open(os.path.join(a.out_dir, "seg_model.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    log(f"final model: lesion {lesion}, tau {model['tau']}, written to {path}")


if __name__ == "__main__":
    main()
