"""Checkpoint selection on the selection subjects (paper: 27 validation subjects, sampling seed 0).

  python -m lesionx2ct.recon.selection --run-dir RUNS/fine_seed0 --data-dir DATA --pretrained DVG_Diffusion.pt

Fine stage: every checkpoint reconstructs each selection subject from its DRR pair (<data-dir>/drr) and is scored by
dense-area Dice, lung MAE, body SSIM and body LPIPS. The checkpoint with the best mean rank over these four metrics is
kept (ties: higher dense-area Dice). Coarse stage: the lowest latent MSE of G_z(c_dual, 0) against the quantized CT
latent wins; the SSIM of the synthesized 45-degree view is reported. Writes select.csv, selected.txt and selected.pt
(a copy of the chosen checkpoint).
"""
import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd
import torch
from skimage.metrics import structural_similarity

from lesionx2ct.recon.common import corrupted, drr_paths, load_trained_model, load_view
from lesionx2ct.recon.dataset import load_model_volume
from lesionx2ct.recon.metrics import ct_metrics, make_lpips
from lesionx2ct.recon.projector import POSES
from lesionx2ct.utils import get_device, load_config, log, read_list, seed_everything, strict_fp32

RANK_METRICS = {"dice_dense": True, "mae_hu_lung": False, "ssim_body": True, "lpips_body": False}  # True = higher is better


def checkpoints(run_dir):
    cks = glob.glob(os.path.join(run_dir, "ckpt", "model-*.pt"))
    return sorted(cks, key=lambda p: int(os.path.basename(p)[6:-3]))


def rank_select(df, metrics):
    rank = pd.concat([df[m].rank(ascending=not up) for m, up in metrics.items() if m in df], axis=1).mean(1)
    df = df.assign(mean_rank=rank)
    return df, df.sort_values(["mean_rank", "dice_dense"], ascending=[True, False]).index[0]


def select_fine(a, cfg, device, subjects):
    lpips_fn = make_lpips(device) if cfg["selection"]["lpips"] else None
    metrics = {m: up for m, up in RANK_METRICS.items() if lpips_fn is not None or m != "lpips_body"}
    size, flip = cfg["model"]["input_size"], cfg["data"]["flip_axes"]
    rows = {}
    for ck in checkpoints(a.run_dir):
        name = os.path.basename(ck)[:-3]
        if corrupted(ck):
            log(f"{name}: skipped, corrupted weights")
            continue
        model, _ = load_trained_model(ck, a.pretrained, device, cfg["model"].get("projector"))
        per = []
        for s in subjects:
            fr, la = (load_view(p, size).to(device) for p in drr_paths(os.path.join(a.data_dir, "drr"), s))
            seed_everything(int(cfg["selection"]["sampling_seed"]))
            pred = model.reconstruct_from_views(fr, la)[0, 0].float().cpu().numpy()
            gt = load_model_volume(a.data_dir, s, size, flip)
            lm = np.load(os.path.join(a.data_dir, "lung", f"{s}.npy"))
            per.append(ct_metrics(gt, pred, lm, lpips_fn))
        df = pd.DataFrame(per)
        rows[name] = {**df.mean().to_dict(), "frac_ratio": df.frac_pred.mean() / max(df.frac_gt.mean(), 1e-9)}
        log(f"{name}: " + " ".join(f"{m} {rows[name][m]:.4f}" for m in metrics))
        del model
    if not rows:
        raise SystemExit("no usable checkpoint")
    return rank_select(pd.DataFrame(rows).T, metrics)


def select_coarse(a, cfg, device, subjects):
    size, flip = cfg["model"]["input_size"], cfg["data"]["flip_axes"]
    rows = {}
    for ck in checkpoints(a.run_dir):
        name = os.path.basename(ck)[:-3]
        if corrupted(ck):
            log(f"{name}: skipped, corrupted weights")
            continue
        model, _ = load_trained_model(ck, a.pretrained, device, cfg["model"].get("projector"))
        mse, ssim45 = [], []
        mm = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-12)  # noqa: E731
        with torch.no_grad():
            for s in subjects:
                ct = torch.from_numpy(load_model_volume(a.data_dir, s, size, flip))[None, None].to(device)
                c = model.vqgan_bp.encode(model.dual_backprojection_from_ct(ct))
                z = model.fit_model(c, torch.zeros(1, device=device, dtype=torch.long))
                mse.append(float(torch.mean((z - model.vqgan.quantize(model.vqgan.encode(ct))) ** 2)))
                coarse = model.vqgan.decode(z, quantize=True).clamp(0, 1)
                d_c, d_g = (mm(model.projector.forward(v, POSES["oblique45"])[0, 0]).double().cpu().numpy()
                            for v in (coarse, ct))
                ssim45.append(structural_similarity(d_g, d_c, data_range=1))
        rows[name] = {"latent_mse": float(np.mean(mse)), "ssim_view45": float(np.mean(ssim45))}
        log(f"{name}: latent_mse {rows[name]['latent_mse']:.4f} ssim_view45 {rows[name]['ssim_view45']:.4f}")
        del model
    if not rows:
        raise SystemExit("no usable checkpoint")
    df = pd.DataFrame(rows).T
    return df, df.latent_mse.astype(float).idxmin()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--selection-list", help="default: <data-dir>/splits/selection.txt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="overrides of the run's config.yaml, e.g. selection.lpips=false")
    a = ap.parse_args()
    cfg = load_config(os.path.join(a.run_dir, "config.yaml"), a.set)
    device = get_device(a.device)
    strict_fp32()
    subjects = read_list(a.selection_list or os.path.join(a.data_dir, "splits", "selection.txt"))
    if cfg["selection"].get("limit"):
        subjects = subjects[:int(cfg["selection"]["limit"])]
    log(f"selecting a {cfg['stage']} checkpoint of {a.run_dir} on {len(subjects)} subjects")
    df, best = (select_coarse if cfg["stage"] == "coarse" else select_fine)(a, cfg, device, subjects)
    df.to_csv(os.path.join(a.run_dir, "select.csv"))
    src = os.path.join(a.run_dir, "ckpt", best + ".pt")
    shutil.copyfile(src, os.path.join(a.run_dir, "selected.pt"))
    with open(os.path.join(a.run_dir, "selected.txt"), "w") as f:
        f.write(best + "\n")
    log(f"selected {best} -> {os.path.join(a.run_dir, 'selected.pt')}\n{df.round(4).to_string()}")


if __name__ == "__main__":
    main()
