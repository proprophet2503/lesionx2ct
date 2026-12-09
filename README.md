# LesionX2CT

**Lesion-aware diffusion for 3D CT reconstruction and tuberculosis lesion segmentation from chest X-rays**

> **Work in progress.** Code, trained weights and results will be released together with the paper.

LesionX2CT reconstructs a 3D chest CT from two X-ray views (frontal and lateral) and segments tuberculosis (TB)
lesions in 3D. General-purpose X-ray-to-CT models are trained to get the overall anatomy right and tend to blur
small, dense TB lesions. LesionX2CT adds lesion-specific supervision so that these lesions are kept. Every lesion
label it uses comes from an automatic pipeline, so no manual annotation is needed to train it.

The repository has two parts:

1. **Reconstruction:** a lesion-aware latent diffusion model, X-rays → CT.
2. **Segmentation:** an automatic pipeline that labels TB lesions and cavities in a chest CT.

<!-- TODO: say how the two parts connect in the paper (for example: segmentation labels used for training or
     evaluation, or segmentation run on the reconstructed CT). -->

## Method

### 1. Reconstruction

LesionX2CT builds on [DVG-Diffusion](https://arxiv.org/abs/2503.17804) and starts from its pretrained weights.
It has two stages:

```text
frontal + lateral X-ray ─► back-projection ─► view encoder (frozen) ─► c_dual
c_dual ─► coarse U-Net ─► coarse CT ─► 45° projection ─► view encoder (frozen) ─► c_45
fine U-Net( c_dual, c_45, z_t ) ─► ẑ0 ─► 100-step DDPM ─► CT VQGAN decoder (frozen) ─► CT 128³
```

1. **Coarse stage.** The coarse U-Net is retrained on TB data to predict the quantized CT latent directly, called
   with t = 0, which is also how inference calls it.
2. **Fine stage.** This stage is the diffusion model. On top of the coarse stage it adds three training signals:
   - **Lesion-weighted latent loss.** Errors on latent voxels that contain dense lung tissue count more:

     ```text
     M_dense = LungMask(CT) ∩ (HU > −600)
     w       = 1 + α · avgpool4(M_dense)        α = 5
     L_lat   = mean( w · (z0 − ẑ0)² )
     ```

   - **Lesion head.** It is an auxiliary segmentation head on the last decoder features (GroupNorm → 1×1×1 conv),
     trained with BCE + soft Dice against `avgpool4(M_dense)` and weighted λ_seg = 0.05. It is used in training
     only.
   - **Projection consistency.** A random slab of the predicted latent is decoded and projected in both input views.
     The loss is an L1 distance to the same projections of the ground-truth CT, weighted λ_proj = 0.005.

The training loss is `L = L_lat + λ_seg · (BCE + Dice) + λ_proj · L_proj`. **LesionX2CT-Lite** is the fine stage
with the lesion-weighted loss only. We report it as an ablation.

The dense-area mask (lung ∩ HU > −600) stands in for TB lesions. It also contains large vessels, so it is not a
lesion annotation.

### 2. Segmentation

The pipeline is rule-based and labels each CT voxel as **0** background, **1** lesion/foci (including
consolidation) or **2** cavity.

```text
CT + lung mask + per-sextant foci/cavity zone scores
 ├─ 1. lung-mask repair (closing along z, hole filling, dilation)
 ├─ 2. dense core: −500 < HU ≤ 200 inside the lung, line-like structures (vessels) removed with a Hessian filter
 ├─ 3. growth of the core into HU > −600 (ground-glass halo)
 ├─ 4. zone gate: keep only lung sextants with a high foci/cavity score
 ├─ 5. border rule: drop lesion voxels at the lung border
 ├─ 6. cavities: low-density lumen (< −850 HU) enclosed by lesion, checked per 3D component
 ├─ 7. anatomy from TotalSegmentator (lobes, liver, spleen, stomach, lung vessels, airways)
 └─ 8. exclusion zones for label 1: near the diaphragm, inside vessels, inside airway walls
```

Planned next steps:
- Halo growth limited to each lobe.
- A false-positive filter per connected component.
- A bronchus test for cavities.

## Data

The CTs come from the [TB Portals](https://tbportals.niaid.nih.gov/) program. Each CT is preprocessed as follows:

1. Resample to 1 mm isotropic.
2. Crop a 320 mm cube around the lungs.
3. Store at 256³, with HU clipped to [−1024, 1476].

For training and evaluation the CT is resized to 128³. The two input views are digitally reconstructed radiographs
(DRRs), computed with DVG-Diffusion's projector, frontal and lateral at 128 × 128.

| Split | Subjects | Use |
|---|---|---|
| train | 1 087 | training |
| val | 196 | 27 subjects for checkpoint selection; the other 169 ("val-169") for reporting |
| test | 275 | held out; these subjects also have a real chest X-ray paired with their CT |

Every patient is in exactly one split.

**This repository contains no patient data.** TB Portals data is covered by a data use agreement: request access
from TB Portals directly. Do not commit CTs, masks, X-rays, per-patient tables or images of patients to this
repository.

## Training

| Setting | Value |
|---|---|
| Initialization | pretrained DVG-Diffusion (LIDC-IDRI), EMA weights |
| Steps / batch | 40 000 / 2 |
| Optimizer | Adam, learning rate 5e-5 with cosine decay to 0 |
| Diffusion | T = 100, cosine schedule, predicts x0 |
| EMA | decay 0.995, every 10 steps, from step 2 000 |
| Precision | FP32 (no TF32, no AMP) |
| Training seeds | 0, 1, 2 for every model |

Training is guarded against rare bad updates: gradient clipping at 1.0, and loss, gradient-norm and weight checks
that skip or roll back a corrupted step. On one RTX 5090, one training run takes about 1.4 h for the coarse stage,
5.2 h for the fine stage and 3.7 h for Lite.

## Evaluation

**Checkpoint selection.** Each run saves 8 checkpoints. Each one is scored on the 27 selection subjects, and the
lowest mean rank over dense-area Dice, lung MAE, body SSIM and body LPIPS wins.

**Reporting.** The chosen checkpoint is run on val with 3 inference seeds and reported on val-169. Statistics are
paired per subject: bootstrap 95 % CI and Wilcoxon test.

| Metric | Meaning |
|---|---|
| `ssim_body`, `mae_hu_body`, `lpips_body` | quality inside the body (LPIPS on axial, coronal and sagittal slices) |
| `mae_hu_lung`, `psnr_lung`, `ssim_lung` | quality inside the lungs |
| `dice_padat` (primary) | Dice of the dense area, LungMask(GT) ∩ HU > −600, between GT and reconstruction |
| `recall_padat`, `frac_pred / frac_gt` | recall of the dense area, read together with how much dense area is predicted |

The test split is evaluated once, after every choice is fixed.

## Results

To be added.

| Method | SSIM body ↑ | Lung MAE (HU) ↓ | LPIPS ↓ | Dense-area Dice ↑ | Dense-area recall ↑ |
|---|---|---|---|---|---|
| DVG-Diffusion (pretrained) | | | | | |
| DVG-Diffusion (fine-tuned) | | | | | |
| LesionX2CT-Lite | | | | | |
| **LesionX2CT** | | | | | |

## Installation

Setup instructions will be added together with the code. The development environment is:

- Python 3.10
- PyTorch 2.8.0 + CUDA 12.8, tested on an NVIDIA RTX 5090
- DVG-Diffusion's DRR projector CUDA extension, built for the local GPU
- LungMask 0.2.20 and TotalSegmentator

## Acknowledgements

- [DVG-Diffusion](https://arxiv.org/abs/2503.17804) for the base model and pretrained weights
- [LungMask](https://github.com/JoHof/lungmask) for lung segmentation
- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) for anatomy and lung vessels
- The [TB Portals](https://tbportals.niaid.nih.gov/) program for the data

## Citation

```bibtex
@inproceedings{lesionx2ct,
  title     = {LesionX2CT: Lesion-Aware Diffusion for 3D CT Reconstruction and Tuberculosis Lesion
               Segmentation from Chest X-rays},
  author    = {TBA},
  booktitle = {TBA},
  year      = {TBA}
}
```

## License

TBA.
