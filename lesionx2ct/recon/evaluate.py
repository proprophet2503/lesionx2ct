"""Evaluate a trained reconstruction model on a subject list (paper: val-169, sampling seeds 0, 1, 2).

  python -m lesionx2ct.recon.evaluate --model RUN/selected.pt --pretrained DVG_Diffusion.pt --data-dir DATA \
      --list DATA/splits/val.txt --exclude DATA/splits/selection.txt --seeds 0 1 2 --out RUN/val

Each subject is reconstructed from its DRR pair; per (subject, seed) metrics go to metrics.csv (resumable), and
summary.csv holds the mean over subjects of the per-subject mean over seeds, with the dense volume ratio.
Never point this at the test split before every choice is frozen.
"""
import argparse
import os

import numpy as np
import pandas as pd

from lesionx2ct.recon.common import drr_paths, load_trained_model, load_view
from lesionx2ct.recon.dataset import load_model_volume
from lesionx2ct.recon.metrics import ct_metrics, make_lpips
from lesionx2ct.utils import get_device, log, read_list, seed_everything, strict_fp32


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--exclude", help="subjects to leave out (for example the selection subjects)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true", help="skip LPIPS (default: as selection.lpips in the run config)")
    ap.add_argument("--save-volumes", action="store_true", help="also keep each reconstruction as .npy (float16)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = get_device(a.device)
    strict_fp32()
    model, ck = load_trained_model(a.model, a.pretrained, device)
    size, flip = model.input_size, ck["config"]["data"]["flip_axes"]
    subjects = read_list(a.list)
    if a.exclude:
        drop = set(read_list(a.exclude))
        subjects = [s for s in subjects if s not in drop]
    if not subjects:
        raise SystemExit("no subjects left to evaluate (is every subject of --list also in --exclude?)")
    use_lpips = not a.no_lpips and ck["config"].get("selection", {}).get("lpips", True)
    lpips_fn = make_lpips(device) if use_lpips else None
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "metrics.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["subject", "seed"])
    have = set(zip(done.subject.astype(str), done.seed.astype(int)))
    rows = done.to_dict("records")
    for i, s in enumerate(subjects, 1):
        todo = [k for k in a.seeds if (s, k) not in have]
        if not todo:
            continue
        gt = load_model_volume(a.data_dir, s, size, flip)
        lm = np.load(os.path.join(a.data_dir, "lung", f"{s}.npy"))
        fr, la = (load_view(p, size).to(device) for p in drr_paths(os.path.join(a.data_dir, "drr"), s))
        for k in todo:
            seed_everything(k)
            pred = model.reconstruct_from_views(fr, la)[0, 0].float().cpu().numpy()
            rows.append({"subject": s, "seed": k, **ct_metrics(gt, pred, lm, lpips_fn)})
            if a.save_volumes:
                os.makedirs(os.path.join(a.out, "recon"), exist_ok=True)
                np.save(os.path.join(a.out, "recon", f"{s}_s{k}.npy"), pred.astype(np.float16))
        pd.DataFrame(rows).to_csv(path, index=False)
        log(f"{i}/{len(subjects)} done")
    df = pd.DataFrame(rows)
    per = df.drop(columns="seed").groupby("subject").mean()
    summary = per.mean()
    summary["dense_ratio"] = per.frac_pred.mean() / max(per.frac_gt.mean(), 1e-9)
    summary["n_subjects"] = len(per)
    summary.to_frame("mean").to_csv(os.path.join(a.out, "summary.csv"))
    log("\n" + summary.round(4).to_string())


if __name__ == "__main__":
    main()
