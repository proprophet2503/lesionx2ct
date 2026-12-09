"""LesionX2CT reconstruction model.

The network layout is DVG-Diffusion's (Xie et al., arXiv:2503.17804): a view-parameter-guided encoder (VPGE) turns the summed
back-projections of the two input views into a latent condition c_dual, a coarse 3D U-Net G_z predicts a first CT
latent, the CT decoder turns it into a coarse volume that is projected at 45 degrees and encoded again (c_45), and a
denoising 3D U-Net g_theta predicts the clean CT latent from (c_dual, c_45, z_t) in T = 100 DDPM steps (cosine
schedule, x0 prediction). The CT VQGAN decoder turns the final latent into a 128^3 volume.

The child modules carry the names of DVG-Diffusion's FineStage (fit_model, fine_model, vqgan, vqgan_bp, vqgan_bp025),
so the released pretrained file DVG_Diffusion.pt loads directly. The wrapper itself (conditioning, losses, sampling)
is written for this repository and runs on any device.

LesionX2CT additions (paper, Section III-C), all switched by the config:
  lesion-weighted latent loss   w = 1 + alpha * pool4(M), M = LungMask(V) and HU(V) > -600
  coarse stage at t = 0         G_z retrained alone to predict the quantized CT latent from c_dual at t = 0
  lesion head                   GroupNorm (8 groups, no affine) + 1x1x1 conv (zero weights, bias -2) on the 128-channel
                                features entering g_theta's last conv; BCE + soft Dice against pool4(M)
  projection consistency        random slab of the predicted latent, straight-through quantization, frozen decoder,
                                L1 between its projections and those of the same ground-truth slab
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lesionx2ct.recon.projector import POSES, make_projector
from lesionx2ct.third_party import unet3d_class, vqgan_module

HU_OFFSET, HU_RANGE = 1024.0, 2500.0  # model intensity v = clip(HU + 1024, 0, 2500) / 2500

# keys of DVG_Diffusion.pt that this wrapper does not use (training-only parts of the VQGANs, an unused LPIPS copy,
# projector constants)
_IGNORED_PRETRAINED = ("perceptual_model.", "fp.", "bp.")
_IGNORED_VQGAN_PARTS = ("perceptual_model.", "image_discriminator.", "video_discriminator.")


def hu_to_model(hu):
    return ((hu + HU_OFFSET).clip(0, HU_RANGE)) / HU_RANGE


def model_to_hu(v):
    return v * HU_RANGE - HU_OFFSET


def cosine_beta_schedule(timesteps, s=0.008):
    """Nichol and Dhariwal (2021), computed in float64 like DVG-Diffusion."""
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return torch.clip(1 - (ac[1:] / ac[:-1]), 0, 0.9999)


def extract(a, t, shape):
    return a.gather(-1, t).reshape(t.shape[0], *((1,) * (len(shape) - 1)))


class Codebook(nn.Module):
    """Buffers of the VQGAN codebook (names as in DVG-Diffusion: embeddings, N, z_avg). Lookup only: frozen."""

    def __init__(self, n_codes, dim):
        super().__init__()
        self.register_buffer("embeddings", torch.randn(n_codes, dim))
        self.register_buffer("N", torch.zeros(n_codes))
        self.register_buffer("z_avg", self.embeddings.clone())


class VQGAN3D(nn.Module):
    """Encoder, decoder and codebook of a DVG-Diffusion 3D VQGAN (building blocks from the upstream code)."""

    def __init__(self, n_hiddens=16, downsample=(4, 4, 4), image_channels=1, embedding_dim=8, n_codes=16384,
                 norm_type="group", padding_type="replicate", num_groups=32):
        super().__init__()
        V = vqgan_module()
        self.encoder = V.Encoder(n_hiddens, list(downsample), image_channels, norm_type, padding_type, num_groups)
        self.decoder = V.Decoder(n_hiddens, list(downsample), image_channels, norm_type, num_groups)
        ch = self.encoder.out_channels
        self.pre_vq_conv = V.SamePadConv3d(ch, embedding_dim, 1, padding_type=padding_type)
        self.post_vq_conv = V.SamePadConv3d(embedding_dim, ch, 1)
        self.codebook = Codebook(n_codes, embedding_dim)

    def encode(self, x):
        """Unquantized latent (B, C, d, h, w)."""
        return self.pre_vq_conv(self.encoder(x))

    @torch.no_grad()
    def quantize(self, z, chunk=8192):
        """Nearest codebook vector per latent voxel. Chunked: the full distance matrix of a 2 x 32^3 latent against
        16,384 codes would need about 4 GB."""
        emb = self.codebook.embeddings
        b, c = z.shape[:2]
        flat = z.permute(0, 2, 3, 4, 1).reshape(-1, c)
        e2 = (emb.t() ** 2).sum(0, keepdim=True)
        idx = torch.cat([torch.argmin((x ** 2).sum(1, keepdim=True) - 2 * x @ emb.t() + e2, dim=1)
                         for x in flat.split(chunk)])
        return emb[idx].reshape(b, *z.shape[2:], c).permute(0, 4, 1, 2, 3).contiguous()

    def decode_latent(self, z):
        return self.decoder(self.post_vq_conv(z))

    def decode(self, z, quantize=True):
        return self.decode_latent(self.quantize(z) if quantize else z)


class LesionX2CT(nn.Module):
    def __init__(self, cfg, device="cpu"):
        """cfg: the 'model' section of configs/reconstruction.yaml plus the 'lesion' section (see build_model)."""
        super().__init__()
        m = cfg["model"]
        self.input_size, self.latent_size = int(m["input_size"]), int(m["latent_size"])
        self.channels = int(m["latent_channels"])
        self.pool = self.input_size // self.latent_size
        Unet3D = unet3d_class()
        self.fit_model = Unet3D(dim=m["coarse_unet"]["dim"], dim_mults=tuple(m["coarse_unet"]["dim_mults"]),
                                channels=self.channels, out_dim=self.channels)
        self.fine_model = Unet3D(dim=m["fine_unet"]["dim"], dim_mults=tuple(m["fine_unet"]["dim_mults"]),
                                 channels=3 * self.channels, out_dim=self.channels)
        vq = dict(m["vqgan"])
        self.vqgan, self.vqgan_bp, self.vqgan_bp025 = VQGAN3D(**vq), VQGAN3D(**vq), VQGAN3D(**vq)
        betas = cosine_beta_schedule(int(m["timesteps"]))
        self.num_timesteps = len(betas)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        post_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        for name, val in dict(
                betas=betas, alphas_cumprod=alphas_cumprod, alphas_cumprod_prev=alphas_cumprod_prev,
                sqrt_alphas_cumprod=alphas_cumprod.sqrt(), sqrt_one_minus_alphas_cumprod=(1 - alphas_cumprod).sqrt(),
                log_one_minus_alphas_cumprod=torch.log(1 - alphas_cumprod),
                sqrt_recip_alphas_cumprod=torch.sqrt(1 / alphas_cumprod),
                sqrt_recipm1_alphas_cumprod=torch.sqrt(1 / alphas_cumprod - 1),
                posterior_variance=post_var, posterior_log_variance_clipped=torch.log(post_var.clamp(min=1e-20)),
                posterior_mean_coef1=betas * alphas_cumprod_prev.sqrt() / (1 - alphas_cumprod),
                posterior_mean_coef2=(1 - alphas_cumprod_prev) * (1 - betas).sqrt() / (1 - alphas_cumprod)).items():
            self.register_buffer(name, val.to(torch.float32))

        les = cfg.get("lesion", {})
        self.stage = "fine"
        self.alpha = float(les.get("alpha", 0.0))
        self.coarse_t0 = bool(les.get("coarse_t0", False))
        self.lambda_seg = float(les.get("lambda_seg", 0.0))
        self.lambda_proj = float(les.get("lambda_proj", 0.0))
        self.proj_slab, self.proj_margin = int(les.get("proj_slab", 8)), int(les.get("proj_margin", 2))
        self.dense_hu = float(les.get("dense_hu", -600))
        self.lesion_head = None
        if les.get("lesion_head", False):
            dim = self.fine_model.final_conv[-1].in_channels
            conv = nn.Conv3d(dim, 1, 1)
            nn.init.zeros_(conv.weight)
            nn.init.constant_(conv.bias, float(les.get("head_bias", -2.0)))
            self.lesion_head = nn.Sequential(nn.GroupNorm(int(les.get("head_groups", 8)), dim, affine=False), conv)
        self.terms = {}
        self.to(device)
        self.projector = make_projector(self.input_size, m.get("projector", "auto"), device)

    # ------------------------------------------------------------------ bookkeeping
    def set_stage(self, stage):
        assert stage in ("coarse", "fine"), stage
        self.stage = stage

    def trainable_children(self):
        if self.stage == "coarse":
            return ["fit_model"]
        return ["fine_model"] + (["lesion_head"] if self.lesion_head is not None else [])

    def saved_children(self):
        """Children a checkpoint keeps: the trained ones (inference drops the lesion head), plus the retrained coarse
        U-Net when the fine stage runs on top of it."""
        out = list(self.trainable_children())
        if self.stage == "fine" and self.coarse_t0:
            out.append("fit_model")
        return out

    def load_pretrained(self, path):
        """Load the EMA weights of the released DVG_Diffusion.pt (LIDC-IDRI)."""
        data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        src = data["ema"] if "ema" in data else data
        own = self.state_dict()
        use = {}
        for k, v in src.items():
            if k.startswith(_IGNORED_PRETRAINED):
                continue
            parts = k.split(".", 1)
            if parts[0].startswith("vqgan") and len(parts) > 1 and parts[1].startswith(_IGNORED_VQGAN_PARTS):
                continue
            if k not in own:
                raise KeyError(f"{path}: unexpected key {k}; is this DVG_Diffusion.pt?")
            if own[k].shape != v.shape:
                raise ValueError(f"{path}: {k} has shape {tuple(v.shape)}, the model expects {tuple(own[k].shape)}")
            use[k] = v
        missing = [k for k in own if k not in use and not k.startswith("lesion_head.")]
        if missing:
            raise KeyError(f"{path}: missing keys {missing[:5]}")
        self.load_state_dict({**own, **use})

    def load_children(self, state, children=None):
        """Overlay saved children (a LesionX2CT checkpoint's 'ema' dict) on the current weights."""
        own = self.state_dict()
        keep = tuple(c + "." for c in children) if children else None
        sd = {k: v for k, v in state.items() if keep is None or k.startswith(keep)}
        unknown = [k for k in sd if k not in own]
        if unknown:
            raise KeyError(f"unknown keys in checkpoint: {unknown[:5]}")
        self.load_state_dict({**own, **sd})

    # ------------------------------------------------------------------ latents
    def _emb_range(self):
        e = self.vqgan.codebook.embeddings
        return e.min(), e.max()

    def normalize_latent(self, z):
        lo, hi = self._emb_range()
        return (z - lo) / (hi - lo) * 2.0 - 1.0

    def denormalize_latent(self, x):
        lo, hi = self._emb_range()
        return (x + 1.0) / 2.0 * (hi - lo) + lo

    # ------------------------------------------------------------------ conditioning
    def dual_backprojection_from_ct(self, ct):
        """Training input: DRRs of the CT in both input poses, each min-max normalized over the whole batch tensor
        (as in DVG-Diffusion), back-projected and summed."""
        total = 0
        for pose in (POSES["frontal"], POSES["lateral"]):
            x = self.projector.forward(ct, pose)
            x = (x - x.min()) / (x.max() - x.min())
            total = total + self.projector.backward(x, pose)
        return total

    def dual_backprojection_from_views(self, frontal, lateral):
        """Inference input: two (1, 1, S, S) images (DRRs or radiographs), each min-max normalized, back-projected."""
        total = 0
        for img, pose in ((frontal, POSES["frontal"]), (lateral, POSES["lateral"])):
            x = (img - img.min()) / (img.max() - img.min())
            total = total + self.projector.backward(x, pose)
        return total

    def oblique_condition(self, z_coarse):
        """c_45: decode the coarse latent, project it at 45 degrees (raw line integrals), back-project, encode."""
        vol = self.vqgan.decode(z_coarse, quantize=True)
        pose = POSES["oblique45"]
        bp = torch.cat([self.projector.backward(self.projector.forward(vol[i:i + 1], pose), pose)
                        for i in range(vol.shape[0])])
        return self.vqgan_bp025.encode(bp)

    # ------------------------------------------------------------------ dense-tissue prior
    def dense_mask(self, ct, lm):
        """M = LungMask & HU > dense_hu on the input grid, as float (B, 1, S, S, S)."""
        return ((lm > 0.5) & (ct > (HU_OFFSET + self.dense_hu) / HU_RANGE)).float()

    def dense_fraction(self, ct, lm):
        """pool_f(M) on the latent grid (f = input / latent size = 4)."""
        return F.avg_pool3d(self.dense_mask(ct, lm), self.pool)

    # ------------------------------------------------------------------ losses
    def q_sample(self, z0, t, noise):
        return extract(self.sqrt_alphas_cumprod, t, z0.shape) * z0 + \
            extract(self.sqrt_one_minus_alphas_cumprod, t, z0.shape) * noise

    def coarse_loss(self, ct):
        with torch.no_grad():
            c_dual = self.vqgan_bp.encode(self.dual_backprojection_from_ct(ct))
            target = self.vqgan.quantize(self.vqgan.encode(ct))
        t0 = torch.zeros(ct.shape[0], device=ct.device, dtype=torch.long)
        loss = F.mse_loss(self.fit_model(c_dual, t0), target)
        self.terms = {"loss_coarse": loss.detach()}
        return loss

    def projection_loss(self, z_pred, ct):
        """Projection consistency on a random slab of proj_slab latent slices (+ proj_margin context each side)."""
        d = z_pred.shape[2]
        s, m = min(self.proj_slab, d), self.proj_margin
        a = int(torch.randint(0, d - s + 1, (1,)))
        lo, hi = max(a - m, 0), min(a + s + m, d)
        z = self.denormalize_latent(z_pred[:, :, lo:hi])
        z = z + (self.vqgan.quantize(z.detach()) - z).detach()  # straight-through: forward quantized, gradient identity
        x = self.vqgan.decode_latent(z)
        f = x.shape[2] // (hi - lo)
        x = x[:, :, f * (a - lo): f * (a - lo + s)].clamp(0, 1)
        z0, z1 = f * a, f * (a + s)
        pred = torch.cat([ct.new_zeros(ct.shape[0], 1, z0, *ct.shape[3:]), x,
                          ct.new_zeros(ct.shape[0], 1, ct.shape[2] - z1, *ct.shape[3:])], dim=2)
        gt = torch.zeros_like(ct)
        gt[:, :, z0:z1] = ct[:, :, z0:z1]
        loss = 0.0
        for pose in (POSES["frontal"], POSES["lateral"]):
            pp = self.projector.forward(pred.contiguous(), pose)
            with torch.no_grad():
                pg = self.projector.forward(gt, pose)
            loss = loss + (pp - pg).abs().mean() / (pg.abs().mean() + 1e-6)
        return loss / 2

    def fine_loss(self, ct, lm=None):
        with torch.no_grad():
            z0 = self.normalize_latent(self.vqgan.encode(ct))
        b = ct.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=ct.device).long()
        noise = torch.randn_like(z0)
        zt = self.q_sample(z0, t, noise)
        with torch.no_grad():
            c_dual = self.vqgan_bp.encode(self.dual_backprojection_from_ct(ct))
            c45 = self.oblique_condition(self.fit_model(c_dual, torch.zeros_like(t) if self.coarse_t0 else t))
        feats = {}
        hook = None
        if self.lesion_head is not None:
            hook = self.fine_model.final_conv[-1].register_forward_hook(lambda mod, inp, out: feats.update(f=inp[0]))
        try:
            z_pred = self.fine_model(torch.cat((c_dual, c45, zt), dim=1), t)
        finally:
            if hook is not None:
                hook.remove()

        if self.alpha:
            if lm is None:
                raise ValueError("the lesion-weighted loss needs a lung mask per subject (lung masks of prepare_data)")
            w = 1 + self.alpha * self.dense_fraction(ct, lm)
            loss = (w * (z0 - z_pred) ** 2).mean()
        else:
            loss = F.mse_loss(z_pred, z0)
        terms = {"loss_latent": loss.detach()}
        if self.lambda_seg:
            target = self.dense_fraction(ct, lm)
            logit = self.lesion_head(feats["f"])
            bce = F.binary_cross_entropy_with_logits(logit, target)
            p = torch.sigmoid(logit)
            dims = (1, 2, 3, 4)
            dice = 1 - (2 * (p * target).sum(dims) + 1) / (p.sum(dims) + target.sum(dims) + 1)
            loss = loss + self.lambda_seg * (bce + dice.mean())
            terms.update(loss_seg_bce=bce.detach(), loss_seg_dice=dice.mean().detach())
        if self.lambda_proj:
            proj = self.projection_loss(z_pred, ct)
            loss = loss + self.lambda_proj * proj
            terms["loss_proj"] = proj.detach()
        self.terms = terms
        return loss

    def forward(self, ct, lm=None):
        return self.coarse_loss(ct) if self.stage == "coarse" else self.fine_loss(ct, lm)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample_from_condition(self, c_dual):
        """100 DDPM steps from noise (x0 prediction, clipped to [-1, 1]), then the CT decoder. Returns (B, 1, S^3) in
        model intensity [0, 1] with values below 0.04 set to 0 (DVG-Diffusion post-processing)."""
        b = c_dual.shape[0]
        t0 = torch.zeros(b, device=c_dual.device, dtype=torch.long)
        c45 = self.oblique_condition(self.fit_model(c_dual, t0))
        x = torch.randn((b, self.channels, *c_dual.shape[2:]), device=c_dual.device)
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((b,), i, device=x.device, dtype=torch.long)
            x0 = self.fine_model(torch.cat((c_dual, c45, x), dim=1), t).clamp(-1.0, 1.0)
            mean = extract(self.posterior_mean_coef1, t, x.shape) * x0 + extract(self.posterior_mean_coef2, t, x.shape) * x
            logvar = extract(self.posterior_log_variance_clipped, t, x.shape)
            noise = torch.randn_like(x)
            nonzero = (1 - (t == 0).float()).reshape(b, *((1,) * (x.ndim - 1)))
            x = mean + nonzero * (0.5 * logvar).exp() * noise
        vol = self.vqgan.decode(self.denormalize_latent(x), quantize=True).clamp(0, 1)
        return torch.where(vol < 0.04, torch.zeros_like(vol), vol)

    @torch.no_grad()
    def reconstruct_from_views(self, frontal, lateral):
        return self.sample_from_condition(self.vqgan_bp.encode(self.dual_backprojection_from_views(frontal, lateral)))


def build_model(cfg, device):
    return LesionX2CT(cfg, device=device)
