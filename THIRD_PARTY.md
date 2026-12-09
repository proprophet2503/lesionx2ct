# Third-party code, weights and licences

This repository contains only code written for LesionX2CT (MIT, see [LICENSE](LICENSE)). Everything below is
downloaded by [`scripts/setup_env.sh`](scripts/setup_env.sh) or by the packages themselves, and is not redistributed here.

## DVG-Diffusion (cloned, not vendored)

| | |
|---|---|
| Source | <https://github.com/xiexing0916/DVG-Diffusion>, commit `46d32ee0542199a6c845e93e50ed04945650b6fc` |
| Paper | Xie et al., DVG-Diffusion: Dual-View Guided Diffusion Model for CT Reconstruction from X-Rays, arXiv:2503.17804 |
| Licence | none published upstream at this commit, so the code is cloned into `third_party/DVG-Diffusion` (gitignored) and never copied into this repository |
| Lineage | its 3D VQGAN is adapted from TATS (Meta, MIT), its 3D U-Net from video-diffusion-pytorch (MIT), its DRR projector from XraySyn (MIT) |

What LesionX2CT imports from the clone, unchanged ([`lesionx2ct/third_party.py`](lesionx2ct/third_party.py)):

- `ddpm/new_unet3d.py`: `Unet3D`, the coarse U-Net G<sub>z</sub> and the denoising U-Net g<sub>θ</sub>
- `vq_gan_3d/model/vqgan.py`: `Encoder`, `Decoder` and `SamePadConv3d`, the CT VQGAN and the two view encoders
- `xraysyn/networks/drr_projector_new.py`: `DRRProjector`, and the CUDA sources in `xraysyn/networks/drr_projector/`, which `setup_env.sh` compiles locally

What this repository re-implements instead of modifying upstream files:

- the diffusion wrapper (conditioning, cosine schedule, training losses and DDPM sampling of DVG-Diffusion's fine stage) in [`lesionx2ct/recon/model.py`](lesionx2ct/recon/model.py). It keeps the module names of the upstream `FineStage` so that the released weights load directly, and it runs on any device (upstream builds CUDA projectors at import time)
- the codebook lookup of the VQGAN (same buffers, nearest-code search done in chunks)
- the lesion-aware additions of the paper: dense-tissue prior, lesion-weighted latent loss, coarse stage at t = 0, lesion head and projection consistency
- the training loop with the stability guards of the paper, checkpoint selection, metrics, data preparation (CT to HDF5 cubes in the geometry of the pretrained models, DRR export) and inference
- a PyTorch parallel-beam stand-in for the projector, used only by the CPU smoke test

## Pretrained weights

| Weights | Source | Licence | Used by |
|---|---|---|---|
| `DVG_Diffusion.pt` (LIDC-IDRI, 2.2 GB) | Hugging Face `xing0916/DVG-Diffusion`, revision `904bf509842850551057e15156da4778950c7907`, SHA-256 `1332871160ecb2928f36e71546cf4e827ac54e9651f579f405d7cdf6ba58c283` | Apache-2.0 | initialization of both reconstruction stages, frozen VQGANs and view encoders at inference |
| LungMask R231 | downloaded by the `lungmask` package | Apache-2.0 | dense-tissue prior, metrics, segmentation lung mask |
| TotalSegmentator `total` and `lung_vessels` | downloaded by the `TotalSegmentator` package | Apache-2.0 (code), see the TotalSegmentator page for the weights | segmentation anatomy |
| AlexNet for LPIPS | downloaded by `torchvision` and `lpips` | BSD-2-Clause (lpips) | reconstruction metrics |

No LesionX2CT weights are distributed. Train them with the commands of the [README](README.md).

## Packages and tools

| Package | Licence | Role |
|---|---|---|
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) 2.18.0 | Apache-2.0 | anatomy for the segmentation |
| [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) 2.8.1 | Apache-2.0 | backbone of TotalSegmentator |
| [LungMask](https://github.com/JoHof/lungmask) 0.2.20 | Apache-2.0 | lung masks |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity) 0.1.4 | BSD-2-Clause | perceptual metric |
| PyTorch, scikit-learn, scikit-image, SciPy, NumPy, SimpleITK, h5py, pandas | BSD-style or Apache-2.0 | general |
| NVIDIA CUDA 12.8 nvcc, cudart and cccl archives | NVIDIA CUDA EULA | building the projector, downloaded into `third_party/cuda-12.8`, not redistributed |

All versions are pinned in [`requirements/`](requirements/).

## Data

TB Portals data are not part of this repository and are subject to the TB Portals data use agreement
(<https://tbportals.niaid.nih.gov>).
