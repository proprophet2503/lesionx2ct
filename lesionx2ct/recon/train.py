"""Train one reconstruction stage.

  python -m lesionx2ct.recon.train --config configs/reconstruction.yaml --variant lesionx2ct --stage coarse \
      --data-dir DATA --out-dir RUNS/coarse_seed0 --seed 0 --pretrained weights/dvg/DVG_Diffusion.pt
  python -m lesionx2ct.recon.train <same arguments> --stage fine --coarse-ckpt RUNS/coarse_seed0/selected.pt --out-dir RUNS/fine_seed0

Recipe (paper, Table VI): start from the pretrained DVG-Diffusion EMA weights; Adam, learning rate 5e-5 with cosine
decay to ~0 over the run; gradient clipping at 1.0; EMA with decay 0.995 every 10 steps from step 2,000; strict FP32;
skip a step whose loss exceeds 20x (or whose gradient norm exceeds 10x) the running median; weight check every 100
steps (non-finite or implausibly large changes are rolled back); a checkpoint of the EMA weights every 5,000 steps.
The seed sets the data order, augmentation, diffusion noise and projection slab, not the initialization.

Resumable: a resume point (resume.pt) is written every `resume_every` steps and on SIGTERM / Ctrl-C; rerunning the
same command continues from it.
"""
import argparse
import copy
import csv
import math
import os
import signal
import time
from collections import deque

import numpy as np
import torch
from torch.utils.data import DataLoader

from lesionx2ct.recon.dataset import CTDataset
from lesionx2ct.recon.model import build_model
from lesionx2ct.utils import (atomic_torch_save, get_device, load_config, log, save_config, seed_everything,
                              strict_fp32)

CKPT_FORMAT = "lesionx2ct-recon-1"


def to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    return copy.deepcopy(x)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


class Trainer:
    def __init__(self, model, cfg, train_set, out_dir, device, seed):
        tr = cfg["training"]
        self.model, self.cfg, self.out_dir, self.device, self.seed = model, cfg, out_dir, device, seed
        self.ema_model = copy.deepcopy(model)
        self.ema_model.projector = model.projector
        self.steps, self.save_every = int(tr["steps"]), int(tr["save_every"])
        self.resume_every = int(tr.get("resume_every", 0))
        self.ema_decay, self.ema_every, self.ema_start = float(tr["ema_decay"]), int(tr["ema_every"]), int(tr["ema_start"])
        self.max_grad_norm = tr.get("grad_clip")
        self.spike_guard, self.grad_guard = float(tr.get("spike_guard", 0)), float(tr.get("grad_guard", 0))
        self.weight_guard = int(tr.get("weight_guard", 0))

        trainable = model.trainable_children()
        for name, module in model.named_children():
            module.requires_grad_(name in trainable)
        self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(tr["lr"]))
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=int(tr.get("lr_period") or self.steps),
                                                                eta_min=float(tr.get("lr_min", 1e-10)))
        gen = torch.Generator()
        gen.manual_seed(seed)
        loader = DataLoader(train_set, batch_size=int(tr["batch_size"]), shuffle=True, generator=gen,
                            num_workers=int(tr.get("num_workers", 0)), pin_memory=device.type == "cuda")
        self.batches = cycle(loader)
        self.step = 0
        self.loss_hist, self.grad_hist = deque(maxlen=200), deque(maxlen=200)
        self.n_skip, self.skip_run, self.n_rollback, self.rollback_run = 0, 0, 0, 0
        self.snap = self.snap_step = self.frozen0 = None
        self.stop = False
        os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)
        self.stats_path = os.path.join(out_dir, "train_stats.csv")

    # ------------------------------------------------------------------ EMA
    def ema_update(self):
        if self.step < self.ema_start:
            self.ema_model.load_state_dict(self.model.state_dict())
            return
        with torch.no_grad():
            for e, p in zip(self.ema_model.parameters(), self.model.parameters()):
                e.mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)

    # ------------------------------------------------------------------ checkpoints
    def saved_state(self, module):
        keep = tuple(c + "." for c in self.model.saved_children())
        return {k: v for k, v in module.state_dict().items() if k.startswith(keep)}

    def meta(self):
        return {"format": CKPT_FORMAT, "stage": self.model.stage, "step": self.step, "seed": self.seed,
                "children": self.model.saved_children(), "config": self.cfg}

    def save_checkpoint(self, k):
        path = os.path.join(self.out_dir, "ckpt", f"model-{k}.pt")
        atomic_torch_save({**self.meta(), "ema": to_cpu(self.saved_state(self.ema_model))}, path)
        log(f"step {self.step}: checkpoint {path}")

    def save_resume(self):
        rng = {"python": __import__("random").getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        atomic_torch_save({**self.meta(), "model": to_cpu(self.saved_state(self.model)),
                           "ema": to_cpu(self.saved_state(self.ema_model)), "opt": self.opt.state_dict(),
                           "sched": self.sched.state_dict(), "rng": rng,
                           "guard": {"loss": list(self.loss_hist), "grad": list(self.grad_hist),
                                     "n_skip": self.n_skip, "n_rollback": self.n_rollback}},
                          os.path.join(self.out_dir, "resume.pt"))

    def load_resume(self, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_children(d["model"])
        self.ema_model.load_children(d["ema"])
        self.opt.load_state_dict(d["opt"])
        self.sched.load_state_dict(d["sched"])
        __import__("random").setstate(d["rng"]["python"])
        np.random.set_state(d["rng"]["numpy"])
        torch.set_rng_state(d["rng"]["torch"])
        if "cuda" in d["rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(d["rng"]["cuda"])
        g = d["guard"]
        self.loss_hist.extend(g["loss"]); self.grad_hist.extend(g["grad"])
        self.n_skip, self.n_rollback = g["n_skip"], g["n_rollback"]
        self.step = d["step"] + 1  # the saved step already ran
        log(f"resumed from {path} at step {self.step}")

    # ------------------------------------------------------------------ guards
    def bad_loss(self, v):
        if not math.isfinite(v):
            return True
        return bool(self.spike_guard and len(self.loss_hist) >= 100 and v > self.spike_guard * np.median(self.loss_hist))

    def bad_grad(self, g):
        if not math.isfinite(g):
            return True
        return bool(self.grad_guard and len(self.grad_hist) >= 20 and g > self.grad_guard * np.median(self.grad_hist))

    def skipped(self, why):
        self.n_skip += 1
        self.skip_run += 1
        log(f"step {self.step}: skipped update ({why}), {self.n_skip} skips so far")
        if self.skip_run > 50:
            raise RuntimeError(f"{self.skip_run} updates in a row were skipped at step {self.step}: training is broken")

    def weight_check(self):
        """Every weight_guard steps: compare trainable weights and EMA with the last snapshot on the CPU. A change above
        max(20 x lr x N, 1e-3) or a non-finite value restores the snapshot (weights, EMA, optimizer, schedule, step).
        Frozen weights are always restored from their first copy."""
        if not self.weight_guard or self.step % self.weight_guard:
            return
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        frozen = [(n, p) for n, p in self.model.named_parameters() if not p.requires_grad]
        ema = dict(self.ema_model.named_parameters())
        now = {"model": to_cpu(dict(trainable)), "ema": to_cpu({n: ema[n] for n, _ in trainable}),
               "opt": to_cpu(self.opt.state_dict()), "sched": copy.deepcopy(self.sched.state_dict())}
        if self.snap is None:
            self.frozen0 = to_cpu(dict(frozen))
            self.snap, self.snap_step = now, self.step
            return
        with torch.no_grad():
            for n, p in frozen:
                p.copy_(self.frozen0[n])
        limit = max(20 * self.opt.param_groups[0]["lr"] * self.weight_guard, 1e-3)
        bad = [f"{k}.{n}" for k in ("model", "ema") for n in now[k]
               if not torch.isfinite(now[k][n]).all() or (now[k][n] - self.snap[k][n]).abs().max() > limit]
        if not bad:
            self.snap, self.snap_step, self.rollback_run = now, self.step, 0
            return
        self.n_rollback += 1
        self.rollback_run += 1
        log(f"step {self.step}: weight check failed ({bad[:3]}), rolling back to step {self.snap_step}")
        if self.rollback_run > 10:
            raise RuntimeError(f"weight check failed {self.rollback_run} times in a row at step {self.step}")
        with torch.no_grad():
            for n, p in trainable:
                p.copy_(self.snap["model"][n])
                ema[n].copy_(self.snap["ema"][n])
        self.opt.load_state_dict(self.snap["opt"])
        self.sched.load_state_dict(self.snap["sched"])
        self.step = self.snap_step

    # ------------------------------------------------------------------ loop
    def train(self):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        new = not os.path.exists(self.stats_path)
        stats = open(self.stats_path, "a", newline="")
        writer = csv.writer(stats)
        if new:
            writer.writerow(["step", "loss", "grad_norm", "lr", "skipped", "terms"])
        params = [p for p in self.model.parameters() if p.requires_grad]
        t0, s0 = time.time(), self.step
        try:
            while self.step <= self.steps:
                batch = next(self.batches)
                ct = batch["data"].to(self.device, non_blocking=True)
                lm = batch["lm"].to(self.device, non_blocking=True) if "lm" in batch else None
                loss = self.model(ct, lm)
                v = loss.item()
                grad_norm, skip = float("nan"), self.bad_loss(v)
                if skip:
                    self.skipped(f"loss {v:.4g}")
                    loss = loss.detach()
                else:
                    loss.backward()
                    if self.max_grad_norm:  # norm measured before clipping
                        grad_norm = torch.nn.utils.clip_grad_norm_(params, float(self.max_grad_norm)).item()
                    else:
                        grad_norm = torch.norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])).item()
                    if self.bad_grad(grad_norm):
                        skip = True
                        self.skipped(f"gradient norm {grad_norm:.4g}")
                    else:  # accepted: the running medians use accepted steps only
                        self.loss_hist.append(v)
                        self.grad_hist.append(grad_norm)
                        self.opt.step()
                        self.skip_run = 0
                self.opt.zero_grad(set_to_none=True)
                lr = self.opt.param_groups[0]["lr"]
                writer.writerow([self.step, f"{v:.6g}", f"{grad_norm:.6g}", f"{lr:.6g}", int(skip),
                                 " ".join(f"{k}={float(x):.5g}" for k, x in self.model.terms.items())])
                self.sched.step()
                if self.step % self.ema_every == 0:
                    self.ema_update()
                self.weight_check()
                if self.step % 50 == 0:
                    rate = (self.step - s0) / max(time.time() - t0, 1e-9)
                    log(f"step {self.step}/{self.steps} loss {v:.4g} lr {lr:.3g} {rate:.2f} steps/s "
                        + " ".join(f"{k} {float(x):.4g}" for k, x in self.model.terms.items()))
                    stats.flush()
                if self.step and self.step % self.save_every == 0:
                    self.save_checkpoint(self.step // self.save_every)
                    self.save_resume()
                elif self.resume_every and self.step and self.step % self.resume_every == 0:
                    self.save_resume()
                if self.stop:
                    self.save_resume()
                    log(f"stopped at step {self.step}; rerun the same command to continue")
                    raise SystemExit(75)
                self.step += 1
        except KeyboardInterrupt:
            self.save_resume()
            log(f"interrupted at step {self.step}; rerun the same command to continue")
            raise SystemExit(75)
        finally:
            stats.close()
        log(f"training finished: {self.steps // self.save_every} checkpoints in {self.out_dir}/ckpt, "
            f"{self.n_skip} skipped updates, {self.n_rollback} rollbacks")


def stage_config(cfg, variant, stage):
    """Resolve the config of one stage of one variant: the variant's lesion settings, and for the coarse stage the
    plain coarse objective."""
    if variant not in cfg["variants"]:
        raise KeyError(f"unknown variant '{variant}', choose from {list(cfg['variants'])}")
    out = {k: v for k, v in cfg.items() if k != "variants"}
    out["lesion"] = dict(cfg["variants"][variant])
    out["variant"], out["stage"] = variant, stage
    if stage == "coarse" and not out["lesion"].get("coarse_t0"):
        raise ValueError(f"variant '{variant}' uses the pretrained coarse U-Net: it has no coarse stage to train")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="lesionx2ct", help="lesionx2ct (full model) or lite")
    ap.add_argument("--stage", choices=["coarse", "fine"], required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-list", help="default: <data-dir>/splits/train.txt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pretrained", required=True, help="DVG_Diffusion.pt (pretrained on LIDC-IDRI)")
    ap.add_argument("--coarse-ckpt", help="fine stage of the full model: selected checkpoint of the coarse stage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    a = ap.parse_args()

    cfg = stage_config(load_config(a.config, a.set), a.variant, a.stage)
    device = get_device(a.device)
    if cfg["training"].get("strict_fp32", True):
        strict_fp32()
    seed_everything(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    save_config({**cfg, "seed": a.seed, "data_dir": os.path.abspath(a.data_dir)}, os.path.join(a.out_dir, "config.yaml"))

    model = build_model(cfg, device)
    model.set_stage(a.stage)
    model.load_pretrained(a.pretrained)
    if a.stage == "fine" and cfg["lesion"].get("coarse_t0"):
        if not a.coarse_ckpt:
            raise SystemExit("the full model's fine stage needs --coarse-ckpt (the selected coarse checkpoint)")
        ck = torch.load(a.coarse_ckpt, map_location="cpu", weights_only=False)
        model.load_children(ck["ema"], ["fit_model"])
        log(f"coarse U-Net from {a.coarse_ckpt} (step {ck['step']})")
    log(f"variant {a.variant}, stage {a.stage}, trainable {model.trainable_children()}, alpha {model.alpha}, "
        f"lambda_seg {model.lambda_seg}, lambda_proj {model.lambda_proj}, coarse_t0 {model.coarse_t0}, "
        f"device {device}, projector {model.projector.backend}")

    d = cfg["data"]
    needs_lung = a.stage == "fine" and (model.alpha or model.lambda_seg)
    train_set = CTDataset(a.data_dir, a.train_list or os.path.join(a.data_dir, "splits", "train.txt"),
                          cfg["model"]["input_size"], d["flip_axes"], d["mirror_p"],
                          os.path.join(a.data_dir, "lung") if needs_lung else None)
    log(f"{len(train_set)} training subjects")
    trainer = Trainer(model, cfg, train_set, a.out_dir, device, a.seed)
    resume = os.path.join(a.out_dir, "resume.pt")
    if os.path.exists(resume):
        trainer.load_resume(resume)
    trainer.train()


if __name__ == "__main__":
    main()
