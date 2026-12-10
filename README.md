<h2 align="center">LesionX2CT: Lesion-Aware Diffusion for 3D CT Reconstruction from Chest X-rays and Tuberculosis Lesion Segmentation</h2>

<p align="center">
  <a href="https://www.python.org/downloads/release/python-3100/"><img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10"></a>
  <a href="https://pytorch.org/get-started/locally/"><img src="https://img.shields.io/badge/PyTorch-2.8%20%2B%20CUDA%2012.8-ee4c2c.svg" alt="PyTorch 2.8 with CUDA 12.8"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green.svg" alt="MIT License (code only)"></a>
  <img src="https://img.shields.io/badge/Task-CXR%20to%20CT%20%2B%20TB%20segmentation-black.svg" alt="Task: chest X-ray to CT and TB lesion segmentation">
  <img src="https://img.shields.io/badge/Data-TB%20Portals%20(restricted)-orange.svg" alt="Data: TB Portals, restricted access">
  <img src="https://img.shields.io/badge/Base%20model-DVG--Diffusion-a50044.svg" alt="Base model: DVG-Diffusion">
</p>

<p align="center">
  Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (Indonesia)
</p>

<table align="center">
  <tr>
    <th>Name</th>
    <th>Affiliation</th>
  </tr>
  <tr>
    <td>Jeremy Mattathias Mboe</td>
    <td>Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (Indonesia)</td>
  </tr>
  <tr>
    <td>Syahri Banun</td>
    <td>Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (Indonesia)</td>
  </tr>
  <tr>
    <td>Mochammad Henry Alifian</td>
    <td>Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (Indonesia)</td>
  </tr>
  <tr>
    <td>Kayla Riza Putri Irjayanto</td>
    <td>Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember (Indonesia)</td>
  </tr>
</table>

| Deliverable | Where |
|---|---|
| Reconstruction (biplanar X-ray to 3D CT) | [`lesionx2ct/recon/`](lesionx2ct/recon/), trained by [`scripts/train_reconstruction.sh`](scripts/train_reconstruction.sh) |
| Segmentation (TB lesion and cavity labels in CT) | [`lesionx2ct/seg/`](lesionx2ct/seg/), trained by [`scripts/train_segmentation.sh`](scripts/train_segmentation.sh) |
| Full pipeline (X-ray pair to CT to label map) | [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) |
| Data preparation (CT to HDF5, splits, lung masks, DRRs) | [`lesionx2ct/data/`](lesionx2ct/data/), run by [`scripts/prepare_data.sh`](scripts/prepare_data.sh) |
| Settings of the paper | [`configs/reconstruction.yaml`](configs/reconstruction.yaml) and [`configs/segmentation.yaml`](configs/segmentation.yaml) |
| End-to-end check on synthetic data (CPU, under a minute) | [`scripts/smoke_test.sh`](scripts/smoke_test.sh) |
| Third-party code, weights and licences | [`THIRD_PARTY.md`](THIRD_PARTY.md) |
| Web annotation tool (CT viewer and lesion/cavity mask editor, login required) | [cut-complete-stuart-pill.trycloudflare.com](https://cut-complete-stuart-pill.trycloudflare.com) |

<p align="center"><img src="assets/fig_workflow.svg" alt="LesionX2CT pipeline: biplanar radiographs are encoded and denoised into a CT latent that is decoded to a CT volume, and the segmentation turns a CT into a 3D label map" width="960"></p>
<p align="center"><sub>The LesionX2CT pipeline. Orange boxes are trained, boxes with a snowflake are frozen pretrained modules. Dashed purple: training-only lesion supervision derived from the CT. Thumbnails show real data from the paper.</sub></p>

---

## Abstract

Chest radiography is the most accessible imaging test for tuberculosis (TB), but it projects the lungs onto a plane, whereas CT shows the extent of lesions and cavities in 3D. LesionX2CT is a pipeline that reconstructs a chest CT from a frontal and a lateral radiograph and labels TB lesions and cavities in CT. The reconstruction extends the dual-view guided latent diffusion model DVG-Diffusion with training signals derived automatically from the CT: a latent loss weighted by a dense-lung-tissue prior, a coarse stage retrained for its inference-time input, an auxiliary lesion head and a projection-consistency loss. The segmentation combines HU rules and TotalSegmentator anatomy with a gradient-boosted component filter, its only trained part, and a separate lumen-based cavity detector. With digitally reconstructed radiographs (DRRs) as input, LesionX2CT improves on a fine-tuned DVG-Diffusion baseline on 169 TB Portals validation subjects (3 training × 3 sampling seeds) in body SSIM (+0.008), lung MAE (−4.5 HU) and dense-area Dice (+0.006, all p < 10<sup>−4</sup>), at a small LPIPS cost (+0.003). The Dice gain falls short of the pre-specified target of +0.03. On 18 CTs annotated by the authors and checked by two radiologists, nested leave-one-case-out validation shows that the segmentation raises the mean lesion Dice of the previous rule-based pipeline from 0.457 to 0.558 (15 of 18 cases improved) and keeps its cavity Dice (0.496). Segmenting reconstructed volumes and testing on real radiographs remain future work.

## Contents

- [Abstract](#abstract)
- [Contents](#contents)
- [1. Method](#1-method)
  - [1.1 Reconstruction](#11-reconstruction)
  - [1.2 Segmentation](#12-segmentation)
  - [1.3 How the two parts connect](#13-how-the-two-parts-connect)
- [2. Installation](#2-installation)
- [3. Data](#3-data)
- [4. Quick start: three commands](#4-quick-start-three-commands)
- [5. Training details](#5-training-details)
- [6. Results](#6-results)
- [7. Limitations](#7-limitations)
- [8. Reproducibility](#8-reproducibility)
- [9. Repository layout](#9-repository-layout)
- [10. Acknowledgements](#10-acknowledgements)
- [11. Licence](#11-licence)
- [12. Citation](#12-citation)

## 1. Method

The input is a frontal and a lateral chest radiograph. The reconstruction turns them into a CT volume of 128<sup>3</sup> voxels, and the segmentation turns a chest CT into a label map with 0 = background, 1 = lesion (foci and consolidation) and 2 = cavity. In the paper each part is evaluated on its own data: the reconstruction against the ground-truth CT, the segmentation against manual masks on real CT.

### 1.1 Reconstruction

**Base model.** DVG-Diffusion (Xie et al., 2025) back-projects each view into a volume with known geometry and sums the two. A view-parameter-guided encoder maps this volume to a latent condition c<sub>dual</sub> (8 × 32<sup>3</sup>). A coarse 3D U-Net G<sub>z</sub> predicts a first CT latent, which the CT VQGAN decoder turns into a coarse volume. That volume is projected at 45° and encoded again (c<sub>45</sub>). A denoising 3D U-Net g<sub>θ</sub> predicts the clean CT latent from (z<sub>t</sub>, c<sub>dual</sub>, c<sub>45</sub>, t) with T = 100 steps, a cosine schedule and x<sub>0</sub> prediction. The VQGANs and the view encoders stay frozen.

**What LesionX2CT adds.** Two variants are trained, both starting from the pretrained DVG-Diffusion EMA weights (LIDC-IDRI):

| Term | Lite | LesionX2CT | Definition |
|---|:---:|:---:|---|
| Dense-tissue prior | yes | yes | M = LungMask R231(V) ∩ {HU(V) > −600} on the 128<sup>3</sup> grid, computed from the training CT |
| Lesion-weighted latent loss | yes | yes | w = 1 + α pool<sub>4</sub>(M), loss = mean of w (z<sub>0</sub> − ẑ<sub>0</sub>)<sup>2</sup>, α = 5 |
| Coarse stage at t = 0 | no | yes | G<sub>z</sub> retrained alone to predict the quantized CT latent from c<sub>dual</sub> at t = 0 (the input it gets at inference), then frozen |
| Lesion head | no | yes | GroupNorm (8 groups, no affine) and a 1×1×1 convolution (zero weights, bias −2) on the 128-channel features entering the last convolution of g<sub>θ</sub>, target pool<sub>4</sub>(M), BCE plus soft Dice, λ<sub>seg</sub> = 0.05, removed at inference |
| Projection consistency | no | yes | random slab of 8 latent slices (2 slices of context per side), straight-through quantization, frozen decoder, L1 between frontal and lateral projections of the slab and of the same ground-truth slab, normalized by the mean ground-truth projection, λ<sub>proj</sub> = 0.005 |

The full objective is L = L<sub>lat</sub><sup>w</sup> + 0.05 L<sub>seg</sub> + 0.005 L<sub>proj</sub>. At inference only the forward path is used: 100 DDPM steps from noise, then the CT decoder.

<p align="center"><img src="assets/fig_recon.svg" alt="Reconstruction architectures: (a) LesionX2CT-Lite, (b) LesionX2CT" width="960"></p>
<p align="center"><sub>Training graphs. (a) Lite fine-tunes g<sub>θ</sub> with the lesion-weighted latent loss and calls the pretrained coarse U-Net with the diffusion step t. (b) LesionX2CT first retrains the coarse U-Net at t = 0, then trains g<sub>θ</sub> with the lesion-weighted loss, the lesion head and projection consistency.</sub></p>

### 1.2 Segmentation

The segmentation labels a chest CT without a learned lesion segmenter. Lesions and cavities are built in separate branches, so the lesion filter cannot remove a cavity. This repository implements the final "hybrid" configuration of the paper (v4b lesion branch with the v4 cavity branch).

- **Anatomy.** TotalSegmentator, used without fine-tuning: the five lung lobes, liver, spleen and stomach (task `total`) and the pulmonary arteries, veins, airways and airway walls (task `lung_vessels`).
- **Lesion branch.** The lung mask is repaired (closing over 5 slices along z, per-slice hole filling, 2 dilations). A dense core is taken as −500 < HU ≤ 200 inside the lung, line-like structures are removed with a multiscale Hessian filter (σ = 2 and 3 mm), and components below 30 voxels are dropped. The core grows by 3 dilations into voxels above −550 HU (ground-glass halo). Anatomical exclusion removes voxels within 3 voxels of the lung border, within 24 mm of liver, spleen or stomach (diaphragm rule), artery and vein voxels outside the dense core (soft vessel rule) and airway walls. A gradient-boosting classifier scores each connected component from 13 features (log volume, mean HU, fraction above −300 HU, vessel and protected-core fractions, upper- and lower-lobe fractions, fraction within 5 mm of the pleura, normalized z and y position, elongation, distances to the diaphragm and to the nearest cavity). Components with a probability below τ = 0.3 are removed, those within 2 mm of a cavity are always kept.
- **Cavity branch.** Lumen candidates are voxels below −850 HU enclosed by the halo-grown lesion within an axial slice, with at least 26 voxels per 3D component. A candidate is a cavity if its wall score w<sub>12</sub> is at least 0.35, at most half of it connects to aerated lung, it does not touch the top slice and it is not elongated (ratio ≤ 4). An elongated lumen is still accepted if it does not touch a TotalSegmentator airway (bronchus test). Each accepted lumen grows by one voxel into voxels below −600 HU and is written last, overwriting label 1.

<p align="center"><img src="assets/fig_seg.svg" alt="Lesion and cavity segmentation, proposed pipeline" width="960"></p>
<p align="center"><sub>Lesion and cavity segmentation (proposed pipeline). TotalSegmentator anatomy (blue arrows) drives anatomical exclusion, the component filter's features and the bronchus test. Only the component filter (orange) is trained, separately in each leave-one-case-out fold.</sub></p>

### 1.3 How the two parts connect

[`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) chains them: the reconstruction writes a CT in HU as NIfTI (128<sup>3</sup>, 2.5 mm voxels for the standard 320 mm cube), and the segmentation resamples it to its 1.25 mm working grid, runs TotalSegmentator and LungMask on it and writes the label map back on the CT grid. **The paper does not evaluate this combination.** The segmentation was designed and validated on real CT at 1.25 mm, and reconstructions are coarser and smoother. End-to-end evaluation (segmenting reconstructed volumes, and reconstructing from real radiographs) is future work, so treat the output of the pipeline as a demonstration, not a validated result.

## 2. Installation

Linux with Python 3.10 and [uv](https://docs.astral.sh/uv/). Training and inference of the reconstruction need an NVIDIA GPU (the paper used one RTX 5090 with 32 GB, driver ≥ 570), the segmentation runs on any CUDA GPU (the paper used an RTX 5050 laptop GPU with 8 GB) or, slowly, on the CPU.

```bash
git clone https://github.com/proprophet2503/lesionx2ct
cd lesionx2ct
scripts/setup_env.sh            # GPU machine: everything below
scripts/setup_env.sh --cpu      # CPU only: enough for scripts/smoke_test.sh
```

`setup_env.sh` does four things:

1. clones [DVG-Diffusion](https://github.com/xiexing0916/DVG-Diffusion) at commit `46d32ee` into `third_party/` (it has no licence file, so it is cloned, never copied into this repository, see [THIRD_PARTY.md](THIRD_PARTY.md))
2. creates two environments from pinned lock files: `.venv/recon` (PyTorch 2.8.0 + CUDA 12.8, [`requirements/recon.lock`](requirements/recon.lock)) and `.venv/seg` (PyTorch 2.7.1, TotalSegmentator 2.18.0, nnU-Net 2.8.1, scikit-learn 1.7.2, [`requirements/seg.lock`](requirements/seg.lock)), the software versions of the paper
3. builds the CUDA DRR projector of DVG-Diffusion with nvcc 12.8 from NVIDIA's redistributable archives (checksums verified, needs GCC ≤ 14 as host compiler, set `CXX_HOST` if it is not `g++-14`)
4. downloads the pretrained DVG-Diffusion weights `DVG_Diffusion.pt` (LIDC-IDRI, 2.2 GB, Apache-2.0) from [Hugging Face](https://huggingface.co/xing0916/DVG-Diffusion) at a pinned revision into `weights/dvg/` and checks their SHA-256

**No trained LesionX2CT weights are distributed.** Section 4 trains them from your data. The only weights needed in advance are the public DVG-Diffusion weights (step 4) and the public LungMask, TotalSegmentator and LPIPS weights, which their packages download on first use.

## 3. Data

**The TB Portals data used in the paper are not publicly available because of ethical agreements.** They were obtained under a data use agreement with the [TB Portals program](https://tbportals.niaid.nih.gov) (NIAID). Researchers can apply for access there. This repository contains no CT, mask, DRR, split list, subject identifier or trained weight.

**Reconstruction data.** One chest CT per subject:

```
DATA/
  ct/<subject>.nii.gz        CT in HU (or ct/<subject>/ holding one DICOM series)
  subjects.csv               optional: subject, patient, test, and strata columns (for example country, infiltrate)
```

[`scripts/prepare_data.sh`](scripts/prepare_data.sh) converts each CT as in the paper (LPS, 1 mm, a 320 mm cube centred on the body and lungs and enlarged in 20 mm steps up to 480 mm when the lungs touch its border, 256<sup>3</sup>, clip(HU + 1024, 0, 2500) as uint16), writes patient-level splits and the checkpoint-selection subset, LungMask R231 lung masks for the dense-tissue prior and the frontal and lateral DRRs of the validation subjects:

```
DATA/
  h5/<subject>.h5            dataset 'ct', 256^3 uint16
  qc.csv                     conversion and lung QC per subject (subjects with cut lungs are excluded)
  splits/train.txt  val.txt  test.txt  selection.txt
  lung/<subject>.npy         lung mask, 128^3, model orientation
  drr/<subject>_frontal.npy  drr/<subject>_lateral.npy   raw DRRs, 128 x 128 (plus .png previews)
```

The paper used 1,087 training, 196 validation and 275 test subjects (split by patient). The 275 test subjects are the only ones with a real radiograph paired with their CT and were held out, never used for any choice. Mark them with `test = 1` in `subjects.csv`. 27 validation subjects, stratified by country and infiltrate, select checkpoints (`--strata country infiltrate`), and results are reported on the other 169 (val-169).

**Segmentation data.** One folder per annotated CT:

```
SEG_DATA/<case>/
  ct.nii.gz                  CT in HU (the paper: isotropic 1.25 mm, other spacings are resampled)
  label.nii.gz               ground truth on the same grid, uint8: 0 background, 1 lesion, 2 cavity
  lung.nii.gz                optional lung mask (default: LungMask R231)
  anatomy/                   optional TotalSegmentator masks (default: computed by train_segmentation.sh)
```

The paper used 18 TB Portals CTs annotated by the authors and checked by two radiologists (lesion volume 30 to 835 mL per case, 16 cases with cavities, 204 cavities of at least 0.05 mL). Lesions include foci and consolidation, cavities are the air lumens. At least 3 cases are needed.

The masks were drawn in our web annotation tool ([cut-complete-stuart-pill.trycloudflare.com](https://cut-complete-stuart-pill.trycloudflare.com)), which shows each CT in axial, coronal and sagittal views with a 3D surface and lets annotators correct a pre-annotation voxel by voxel. Access requires an account; contact the authors for credentials. The address is a temporary tunnel and may change.

## 4. Quick start: three commands

After `scripts/setup_env.sh` and `scripts/prepare_data.sh --data-dir DATA --strata country infiltrate`:

```bash
# 1) train the reconstruction: coarse stage, selection, fine stage, selection -> runs/recon/model_selected.pt
scripts/train_reconstruction.sh --data-dir DATA --out-dir runs/recon --variant lesionx2ct --seed 0 --gpu 0

# 2) train the segmentation: anatomy, nested leave-one-case-out, final filter -> runs/seg/seg_model.pkl
scripts/train_segmentation.sh --data-dir SEG_DATA --out-dir runs/seg --seed 0 --gpu 0

# 3) X-ray pair -> reconstructed CT (NIfTI) -> 3D label map (0 background, 1 lesion, 2 cavity)
scripts/run_pipeline.sh --frontal DATA/drr/<subject>_frontal.npy --lateral DATA/drr/<subject>_lateral.npy \
  --recon-model runs/recon/model_selected.pt --seg-model runs/seg/seg_model.pkl --out-dir outputs/<subject> --gpu 0
```

Command 3 writes `outputs/<subject>/ct_reconstructed.nii.gz` and `outputs/<subject>/labels.nii.gz`. The views can be raw DRRs (`.npy`), images (`.png`, `.jpg`, `.tif`) or `.nii.gz`/`.dcm` files, in the orientation of the DRRs that `prepare_data.sh` writes. Real radiographs have not been evaluated (Section 7). Every script prints its options with `--help`. `--gpu cpu` runs on the CPU, and `--set key=value` overrides any value of the YAML configs.

To check an installation without data, run the smoke test. It generates synthetic chest-like phantoms, random stand-in weights and a tiny model, then runs all three commands (and data preparation) on the CPU:

```bash
scripts/smoke_test.sh
```

Output on the development machine (CPU, 4 threads):

```
[21:34:07] 6/6 checks (and the segmentation alone on a synthetic CT with known lesions)
reconstructed CT (32, 32, 32), HU -1024 to 1476, labels [0]
synthetic case_00: labels [0, 1, 2], lesion Dice vs phantom 0.969 (training case)
nested LOCO, 4 cases, seed 0
lesion Dice (label > 0)   0.834
sensitivity / precision   0.743 / 0.998
cavity Dice (4 cases with cavities) 1.000
cavities found 4/4, predicted cavities that are true 4/4
[21:34:08] smoke test passed in 22 s
```

These numbers only show that the code runs. The reconstruction in the smoke test has random weights, so its label map is empty.

## 5. Training details

**Reconstruction** ([`configs/reconstruction.yaml`](configs/reconstruction.yaml), Table "Training recipe" of the paper):

| Setting | Value |
|---|---|
| Initialization | pretrained DVG-Diffusion (LIDC-IDRI), EMA weights |
| Steps and batch | 40,000 steps, batch 2, checkpoint every 5,000 steps |
| Optimizer | Adam, learning rate 5 × 10<sup>−5</sup>, cosine decay to 0 |
| Diffusion | T = 100, cosine β schedule, predicts z<sub>0</sub> |
| EMA | decay 0.995, every 10 steps from step 2,000 |
| Precision | FP32 (no TF32, no mixed precision) |
| Stability | gradient clipping at 1.0, skip a step if the loss exceeds 20× or the gradient norm 10× its running median, weight check every 100 steps |
| Augmentation | left-right mirror with p = 0.5 (CT and lung mask) |
| Lesion terms | α = 5, λ<sub>seg</sub> = 0.05, λ<sub>proj</sub> = 0.005 |
| Seeds | training 0, 1, 2 (data order, augmentation, diffusion noise and projection slab, not the initialization), sampling 0, 1, 2 |
| Checkpoint selection | 27 selection subjects, sampling seed 0. Fine stage: best mean rank of dense-area Dice, lung MAE, body SSIM and body LPIPS. Coarse stage: lowest latent error |
| Time on one RTX 5090 | Lite 3.7 h, coarse stage 1.4 h, fine stage of LesionX2CT 5.2 h |

`--variant lite` trains LesionX2CT-Lite (fine stage only, α = 5). `--evaluate` scores the selected model on the validation subjects outside the selection subset with 3 sampling seeds and writes `eval_val/summary.csv`.

**Segmentation** ([`configs/segmentation.yaml`](configs/segmentation.yaml)):

| Setting | Value |
|---|---|
| Dense core | −500 < HU ≤ 200 in the repaired lung, Hessian line filter σ = 2 and 3 mm (line > 40 and line > 1.5 × dot), components ≥ 30 voxels |
| Search grid (nested LOCO) | halo −550 HU, halo depth 2, 3 or 4 dilations, diaphragm distance 16 or 24 mm, components split at lobe borders or not |
| Selected setting | halo −550 HU, 3 dilations, 24 mm, no split, τ = 0.3 |
| Component filter | HistGradientBoostingClassifier: 100 iterations, learning rate 0.05, 15 leaf nodes, L2 1.0, positive if ≥ 30 % of the component lies in the ground truth |
| Threshold τ | from 0.05 to 0.70 in steps of 0.05, by 3-fold GroupKFold over the training cases |
| Cavity rules (fixed) | lumen < −850 HU, ≥ 26 voxels, wall score ≥ 0.35, connection to aerated lung ≤ 0.5, elongation ≤ 4 or no airway contact, rim into < −600 HU |
| Seed | filter seed 0 (the paper reports seed 0) |
| Time | TotalSegmentator about 1.5 min per case on an RTX 5050, the rest on the CPU |

`train_segmentation.sh` caches anatomy and per-case features in the output folder, so a rerun with another seed is fast.

## 6. Results

All numbers are copied from the paper. They come from the TB Portals data, which this repository does not contain. **The reconstruction was evaluated with DRR inputs only**, and **the segmentation was evaluated by nested leave-one-case-out (LOCO) on 18 annotated CTs**. The two parts were never evaluated together.

**Reconstruction on val-169** (169 subjects). B0: pretrained DVG-Diffusion. E2: fine-tuned with the plain loss. MAE in HU. Dice, recall and ratio refer to the dense area (lung, HU > −600), ratio = predicted / true dense volume (1 is ideal). Lite and LesionX2CT (α = 5): mean of 3 training seeds × 3 sampling seeds; Lite α = 2: one training seed.

| Method | SSIM ↑ | MAE ↓ | MAE<sub>lung</sub> ↓ | LPIPS ↓ | Dice ↑ | Rec. ↑ | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.504 | 174.3 | 129.0 | 0.176 | 0.366 | 0.385 | 1.04 |
| E2 | 0.556 | 149.5 | 127.2 | 0.146 | 0.393 | 0.410 | 1.06 |
| Lite, α = 2 | 0.557 | 149.7 | 128.2 | **0.145** | 0.395 | 0.424 | 1.11 |
| Lite (ours) | 0.555 | 150.0 | 129.2 | **0.145** | 0.397 | **0.433** | 1.16 |
| LesionX2CT | **0.564** | **147.0** | **122.7** | 0.149 | **0.399** | 0.431 | 1.13 |

**Paired differences to E2 on val-169** (n = 169, bootstrap 95 % CI). All differences have Wilcoxon p < 0.001 except those marked ns (p > 0.1). MAE<sub>dense</sub>: MAE inside the true dense area.

| Δ vs E2 (95 % CI) | Lite | LesionX2CT |
|---|:---:|:---:|
| Dense Dice | +0.004 (0.002, 0.006) | +0.006 (0.004, 0.009) |
| Dense recall | +0.022 (0.019, 0.025) | +0.020 (0.017, 0.024) |
| SSIM (body) | −0.000 (−0.002, 0.001)<sup>ns</sup> | +0.008 (0.006, 0.011) |
| MAE<sub>lung</sub> (HU) | +1.9 (1.2, 2.8) | −4.5 (−6.3, −2.6) |
| MAE<sub>dense</sub> (HU) | −12.8 (−14.1, −11.6) | −20.3 (−22.2, −18.4) |
| LPIPS | −0.000 (−0.001, 0.000)<sup>ns</sup> | +0.003 (0.002, 0.004) |

The pre-specified hypothesis H1 (dense-area Dice gain of +0.03) is not met: the gain of LesionX2CT is significant (p = 1.1 × 10<sup>−8</sup>) but 0.006. Retraining the coarse stage at t = 0 lowers its latent error on the selection subjects from 1.18 to 0.74 and raises the SSIM of the synthesized 45° view from 0.802 to 0.851. Selected checkpoints: Lite 30k, 25k and 35k, LesionX2CT 25k, 35k and 35k steps for seeds 0, 1 and 2.

<p align="center"><img src="assets/fig_qual.png" alt="Qualitative reconstruction slices and absolute error maps for low, middle, and high lesion burden subjects" width="960"></p>
<p align="center"><sub>Axial slices (left, lung window −1350 to 150 HU) and absolute error maps (right, 0 to 400 HU) of three val-169 subjects with low, middle and high lesion burden. Yellow: volume dense-area Dice. White: slice lung MAE (HU).</sub></p>

<p align="center"><img src="assets/fig_ckpt.svg" alt="Checkpoint scores on the 27 selection subjects across training steps" width="960"></p>
<p align="center"><sub>Checkpoint scores on the 27 selection subjects (sampling seed 0). Thin lines: training seeds. Thick: mean. Dashed: E2 at its selected checkpoint.</sub></p>

**Segmentation, mean lesion Dice on the 18 annotated CTs** (nested LOCO, filter seed 0): all cases, earlier annotation round (n = 5) and current round (n = 13). Up/down: cases better/worse than the rule-only baseline, two-sided sign test. Anatomical exclusion: diaphragm 8 mm, hard vessel mask, airway walls.

| Method | All | Earlier | Current | Up/down (p) |
|---|---:|---:|---:|---:|
| Rule-only baseline | 0.457 | 0.700 | 0.363 | – |
| + Anatomical exclusion | 0.489 | 0.705 | 0.405 | 12/6 (0.24) |
| + Soft vessels & filter | 0.530 | 0.744 | 0.448 | 14/4 (0.031) |
| + Tuned halo & diaphragm | **0.559** | 0.755 | **0.484** | 16/2 (0.001) |
| Proposed pipeline | 0.558 | **0.762** | 0.480 | 15/3 (0.008) |

<p align="center"><img src="assets/fig_seg_vis.png" alt="3D and multi-planar lesion and cavity segmentation visualization for two annotated CTs" width="960"></p>
<p align="center"><sub>Lesion (red) and cavity (blue) labels of two annotated CTs: (a) earlier-round case (lesion Dice 0.85) and (b) current-round case near the median (lesion Dice 0.64). Out-of-fold predictions (filter seed 0).</sub></p>

**Comparison with segmentation baselines on the 18 annotated CTs.** Dice, sensitivity and precision of label > 0. Cavity Dice over the 16 cases with cavities (–: no cavity label). Proposed pipeline: mean over filter seeds 0 to 2.

| Method | Dice | Sens. | Prec. | Cav. Dice |
|---|---:|---:|---:|---:|
| HAA (−600 to −250 HU) | 0.152 | 0.285 | 0.129 | – |
| Opacity (−600 to 200 HU) | 0.296 | **0.784** | 0.207 | – |
| PHO (HU > −200) | 0.335 | 0.453 | 0.330 | – |
| TotalSegmentator nodules | 0.153 | 0.094 | **0.613** | – |
| AE+HU-MIL pre-annotation | 0.338 | 0.286 | 0.595 | 0.370 |
| Coarse zone-gated core | 0.214 | 0.189 | 0.356 | 0.000 |
| Tuned HU threshold | 0.402 | 0.713 | 0.329 | – |
| Rule-only baseline | 0.457 | 0.767 | 0.367 | 0.495 |
| Proposed pipeline | **0.558** | 0.664 | 0.527 | **0.496** |

**Cavity segmentation on the 16 cases with cavities.** Sens.: share of the 204 ground-truth cavities (≥ 0.05 mL) that are detected (count). Prec.: share of predicted cavities that are correct. Patients: patients with at least one detected cavity.

| Method | Dice | Sens. | Prec. | Patients |
|---|---:|---:|---:|---:|
| Rule-only baseline | 0.495 | 0.41 (83) | 0.71 (62/87) | 12/16 |
| Relaxed cavity rules (LOCO) | 0.474 | **0.48** (97) | 0.61 (74/122) | 12/16 |
| Proposed pipeline | **0.496** | 0.42 (86) | 0.69 (66/95) | **13/16** |

## 7. Limitations

From the paper:

1. The reconstruction inputs are DRRs. Real radiographs differ in contrast, scatter and positioning, and the 275 test subjects with real radiographs have not been evaluated.
2. The dense-area prior and metric include vessels, so dense-area Dice is only a proxy for lesion fidelity.
3. The segmentation has not been evaluated on reconstructions, which are 128<sup>3</sup> volumes at 2.5 mm and thus coarser than the CTs the segmentation was designed on. The output of `run_pipeline.sh` is therefore unvalidated.
4. The segmentation was designed and validated on the same 18 cases. Nested LOCO prevents leakage in parameter selection but not in the design of the rules and grids, so its results are optimistic, and new cases annotated from empty masks are needed. Its ground truth has known biases: the current round started from the v1 pre-annotation (anchoring), and the two rounds follow different conventions (hybrid Dice 0.762 vs 0.480).
5. The paper reports filter seed 0 only. The filter's early stopping uses a random validation split, so results may vary with the seed. The chosen halo threshold (−550 HU) and diaphragm distance (24 mm) lie at the edge of their grids.
6. α was fixed, not tuned.

Specific to this repository: the lung masks of the annotated CTs in the paper came from the annotation-preparation step, while this code computes them with LungMask R231 by default (put a `lung.nii.gz` in a case folder to use your own). The training code is a clean rewrite of the research code with the same settings, and its results on the paper's data have not been regenerated with this repository.

## 8. Reproducibility

- **Versions.** Python 3.10, PyTorch 2.8.0 + CUDA 12.8 for the reconstruction, PyTorch 2.7.1, TotalSegmentator 2.18.0, nnU-Net 2.8.1 and scikit-learn 1.7.2 for the segmentation. Every package is pinned in [`requirements/`](requirements/) (`*-cpu.lock` for CPU-only machines). [`scripts/lock_requirements.sh`](scripts/lock_requirements.sh) regenerates the locks from the `.in` files.
- **Pinned third-party inputs.** DVG-Diffusion commit `46d32ee0542199a6c845e93e50ed04945650b6fc`, weights from Hugging Face revision `904bf509842850551057e15156da4778950c7907` with SHA-256 `1332871160ecb2928f36e71546cf4e827ac54e9651f579f405d7cdf6ba58c283`, CUDA 12.8 archives with SHA-256 checks.
- **Determinism.** Training runs in strict FP32 with cuDNN autotuning off. The seed fixes data order, augmentation, diffusion noise and the projection slab. GPU kernels (including the DRR projector) are not bit-deterministic, so reruns agree closely but not exactly (the paper reports SD of dense-area Dice across training seeds of at most 0.001).
- **Resumable.** Training writes a resume point every 1,000 steps and on SIGTERM or Ctrl-C. Rerunning the same command continues from it, and finished stages are skipped.
- **Evaluation protocol.** Choose everything on the training and validation subjects. `prepare_data.sh` renders no DRRs and computes no lung masks for the test split, and no script reads it.
- **Every setting in one place.** All values of Section 5 live in the two YAML configs, and each run saves its resolved config next to its checkpoints.
- **Smoke test.** `scripts/smoke_test.sh` runs data preparation and all three commands on synthetic phantoms on the CPU.

## 9. Repository layout

```
configs/
  reconstruction.yaml        reconstruction settings of the paper (variants lite, lesionx2ct, baseline)
  segmentation.yaml          segmentation settings of the paper (final hybrid configuration, search grid)
  smoke/                     tiny settings for the smoke test
lesionx2ct/
  recon/                     model (DVG-Diffusion building blocks + lesion-aware losses), projector, dataset,
                             training loop, checkpoint selection, metrics, evaluation, inference
  seg/                       anatomy (TotalSegmentator), candidates, cavity branch, lesion branch, component filter,
                             training with nested LOCO, inference, metrics
  data/                      CT to HDF5, splits, lung masks, DRR rendering, synthetic phantoms
  third_party.py             loads the DVG-Diffusion modules from the cloned repository
  utils.py                   configs, logging, seeding, files
scripts/
  setup_env.sh               clone DVG-Diffusion, environments, CUDA projector, pretrained weights
  prepare_data.sh            data preparation for the reconstruction
  train_reconstruction.sh    command 1
  train_segmentation.sh      command 2
  run_pipeline.sh            command 3
  smoke_test.sh              end-to-end check on synthetic data
  lock_requirements.sh       regenerate the pinned requirements
requirements/                pinned requirements (recon, seg, CUDA and CPU)
assets/                      figures from the paper (architecture diagrams and results)
THIRD_PARTY.md               third-party code, weights and their licences
third_party/  weights/  .venv/   created by setup_env.sh, not in git
```

## 10. Acknowledgements

Data were obtained from the [TB Portals](https://tbportals.niaid.nih.gov), an open-access TB data resource supported by the National Institute of Allergy and Infectious Diseases (NIAID) Office of Cyber Infrastructure and Computational Biology (OCICB) in Bethesda, MD. These data were collected and submitted by members of the [TB Portals Consortium](https://tbportals.niaid.nih.gov/Partners). Investigators and other data contributors that originally submitted the data to the TB Portals did not participate in the design or analysis of this study. We thank the two radiologists who trained the annotators and checked all ground-truth masks.

The reconstruction builds on [DVG-Diffusion](https://github.com/xiexing0916/DVG-Diffusion) (Xie et al., 2025) and its pretrained weights, including the DRR projector from XraySyn. The segmentation uses [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (Wasserthal et al., 2023), and both parts use [LungMask](https://github.com/JoHof/lungmask) (Hofmanninger et al., 2020). Details and licences: [THIRD_PARTY.md](THIRD_PARTY.md). This work received no external funding.

## 11. Licence

The code in this repository is released under the [MIT Licence](LICENSE). It does not cover third-party code and weights (DVG-Diffusion is cloned, not redistributed, and has no licence file upstream, see [THIRD_PARTY.md](THIRD_PARTY.md)) or the TB Portals data, which are subject to the TB Portals data use agreement.

## 12. Citation

```bibtex
@misc{mboe2026lesionx2ct,
  title        = {{LesionX2CT}: Lesion-Aware Diffusion for {3D} {CT} Reconstruction from Chest {X}-rays and Tuberculosis Lesion Segmentation},
  author       = {Mboe, Jeremy Mattathias and Banun, Syahri and Alifian, Mochammad Henry and Irjayanto, Kayla Riza Putri},
  year         = {2026},
  institution  = {Department of Informatics Engineering, Institut Teknologi Sepuluh Nopember},
  howpublished = {\url{https://github.com/proprophet2503/lesionx2ct}}
}
```

Please also cite the works this code builds on:

```bibtex
@misc{xie2025dvg,
  author        = {Xie, Xing and Liu, Jiawei and Fan, Huijie and Han, Zhi and Tang, Yandong and Qu, Liangqiong},
  title         = {{DVG-Diffusion}: Dual-View Guided Diffusion Model for {CT} Reconstruction from {X}-Rays},
  year          = {2025},
  eprint        = {2503.17804},
  archiveprefix = {arXiv}
}

@article{wasserthal2023totalseg,
  author  = {Wasserthal, Jakob and Breit, Hanns-Christian and Meyer, Manfred T. and Pradella, Maurice and Hinck, Daniel and Sauter, Alexander W. and Heye, Tobias and Boll, Daniel T. and Cyriac, Joshy and Yang, Shan and Bach, Michael and Segeroth, Martin},
  title   = {{TotalSegmentator}: Robust Segmentation of 104 Anatomic Structures in {CT} Images},
  journal = {Radiol. Artif. Intell.}, volume = {5}, number = {5}, pages = {e230024}, year = {2023},
  doi     = {10.1148/ryai.230024}
}

@article{hofmanninger2020lungmask,
  author  = {Hofmanninger, Johannes and Prayer, Florian and Pan, Jeanny and R{\"o}hrich, Sebastian and Prosch, Helmut and Langs, Georg},
  title   = {Automatic lung segmentation in routine imaging is primarily a data diversity problem, not a methodology problem},
  journal = {Eur. Radiol. Exp.}, volume = {4}, number = {1}, pages = {50}, year = {2020},
  doi     = {10.1186/s41747-020-00173-2}
}

@article{rosenthal2017tbportals,
  author  = {Rosenthal, Alex and Gabrielian, Andrei and Engle, Eric and Hurt, Darrell E. and Alexandru, Sofia and Crudu, Valeriu and others},
  title   = {The {TB} Portals: an Open-Access, Web-Based Platform for Global Drug-Resistant-Tuberculosis Data Sharing and Analysis},
  journal = {J. Clin. Microbiol.}, volume = {55}, number = {11}, pages = {3267--3282}, year = {2017},
  doi     = {10.1128/JCM.01013-17}
}
```
