#import "@preview/charged-ieee:0.1.4": ieee
#import "lib.typ": *

#show: ieee.with(
  title: [Adapting a Dual-View Guided Diffusion Model for Lesion-Aware 3D CT Reconstruction from Chest Radiographs in Pulmonary Tuberculosis],
  authors: (
    (
      name: "Syahri Banun, Jeremy Mattathias Mboe, Mochammad Henry Alifian, and Kayla Riza Putri Irjayanto",
      department: [Department of Biomedical Engineering],
      organization: [Institut Teknologi Sepuluh Nopember (ITS)],
      location: [Surabaya, Indonesia],
      // e-mails in author order: Banun 003, Jeremy 009, Henry 024, Kayla 028
      email: "{5054241003, 5054241009, 5054241024, 5054241028}@student.its.ac.id",
    ),
  ),
  abstract: [
    Chest radiography (CXR) is the backbone of tuberculosis (TB) case finding, yet its projection hides cavities and early consolidation that computed tomography (CT) reveals, and CT is scarce in the primary care of high-burden countries such as Indonesia. We study whether a dual-view guided latent diffusion model (DVG-Diffusion), pretrained on lung-cancer screening CT, can be adapted to reconstruct the 3D lung CT of TB patients from radiographs. The released DVG model serves as baseline (B0). Our TB-adapted DVG keeps its architecture and adds lung-aware cube centering, an on-the-fly pre-processing hook for digitally reconstructed radiographs (DRRs), a single-view mode in which the frozen coarse stage synthesizes the lateral view, fine-stage-only training, a lesion-weighted latent loss, and integrity guards against silent GPU errors. Using 1,558 patients of the multinational TB Portals cohort with leakage-free patient-level splits, we introduce a lesion-aware evaluation protocol that adds lung-ROI error and a dense-region Dice tracking consolidation-like voxels (HU $> -600$) to body-masked SSIM, and an autoencoder ceiling that separates representation limits from conditioning limits. B0 recovers lung shape (lung Dice 0.912) but not TB lesions. Fine-tuning on TB with two DRR views raises body SSIM from 0.503 to 0.556 and dense-region Dice from 0.366 to 0.393, still far below the 0.709 ceiling; replacing the lateral view by a synthesized one drops SSIM to 0.41. On 266 real CXR--CT pairs, real radiographs lower lung Dice from 0.909 to 0.663, and framing alignment with contrastive style translation recovers 52% of this gap. Lesion preservation and the real-CXR gap are the two barriers to clinically useful pseudo-CT for TB.
  ],
  index-terms: ("tuberculosis", "chest radiography", "CT reconstruction", "diffusion models", "digitally reconstructed radiograph", "domain gap", "TB Portals"),
  bibliography: bibliography("references.bib"),
  figure-supplement: [Fig.],
)

= Introduction

Tuberculosis (TB) remains the leading cause of death from a single infectious agent~@gbd2026tb. In 2024 an estimated 10.7 million people fell ill with TB; eight countries accounted for two thirds of the cases, and Indonesia alone contributed 10%, second only to India~@who2025. Indonesia also carries the largest gap between estimated incidence and notified cases~@who2025, which means that a large pool of undiagnosed and potentially infectious people remains in the community.

Finding these people depends on imaging. Pooled national prevalence surveys show that about half of bacteriologically confirmed pulmonary TB is subclinical, i.e., without recognizable symptoms~@hamada2023 @stuck2024. In Viet Nam, roughly 98% of people with pulmonary TB had TB-presumptive abnormalities on CXR, while 32% reported no symptoms~@innes2024, and CXR screening also detects subclinical disease among household contacts~@tan2024. The World Health Organization (WHO) therefore recommends CXR, read by humans or by computer-aided detection (CAD), for systematic screening~@who2021screening. Indonesian programmes already run mobile CXR-based active case finding (ACF)~@kaku2024 @ananda2023, and ultra-portable units are extending screening to remote settings~@srivastava2026.

CXR, however, compresses the thorax into a single plane. Ribs, mediastinum, heart, and diaphragm overlap the lung parenchyma, so small cavities, early consolidation, and centrilobular nodules can be obscured~@feyisa2023 @nachiappan2017. Expert reading shows substantial within- and between-observer variability~@hansun2023. CAD software reduces this dependence on readers, but it outputs a scalar abnormality score whose threshold must be tuned to each population~@sung2025 @scott2025 @macpherson2025 @han2025, and it gives the clinician no three-dimensional information on lesion extent.

Chest CT reveals cavitation, consolidation, and nodular lesions that are often missed on radiographs~@bangare2025, and it is used both to screen for active pulmonary TB and to follow treatment response~@lan2026. Cavity wall thickness, surrounding consolidation, and satellite nodules guide differential diagnosis~@nunes2025, and cavities themselves are associated with treatment failure, transmission, and mortality~@chen2025. CT is nevertheless expensive, concentrated in referral hospitals, and dose-intensive: a standard chest CT delivers about 7 mSv against about 0.1 mSv for a posteroanterior (PA) plus lateral radiograph~@mettler2008, and repeated CT during follow-up raises further concern~@lan2026. In the primary care of low- and middle-income countries, the patient who needs CT most often has access to CXR only~@dewilde2025.

Deep generative models can estimate a CT-like volume ("pseudo-CT") from one or two radiographs~@ying2019 @dewilde2025 @alakmeh2025. Feasibility has been shown for the spine, skull, and abdominal organs~@bottini2025 @zanier2026 @pan2026x2shape, and diffusion models now lead chest reconstruction benchmarks~@xie2026dvg @liu2024diffux2ct @rath2026axon. Three gaps prevent their use for TB. First, chest models are trained on lung-cancer screening data such as LIDC-IDRI~@armato2011, whose nodules differ from the consolidations and cavities of TB. Second, most methods are evaluated only on DRRs, not on real radiographs~@rath2026axon. Third, global image metrics are dominated by air, bone, and soft tissue outside the lung, and they say little about whether a lesion survived reconstruction. The only TB study we found generated synthetic CT with X2CT-GAN as an auxiliary input for classification~@lewis2021, without measuring fidelity against the patient's own CT.

This paper adapts DVG-Diffusion~@xie2026dvg to pulmonary TB on the TB Portals cohort~@rosenthal2017 @bui2023, keeping the released model as baseline. Our contributions are:
+ *A TB-specific, leakage-free benchmark.* 1,558 patients from five countries, split at patient level with country $times$ infiltrate stratification, and 275 real CXR--CT pairs locked as the test set.
+ *A TB-adapted DVG.* Lung-aware cube centering that removes the apical truncation of the reference pipeline, a DRR pre-processing hook, a single-view mode that reuses the frozen coarse stage as lateral-view synthesizer, a lesion-weighted latent loss, and training guards that make fine-tuning reliable on consumer GPUs without ECC memory (@tab:mods).
+ *A lesion-aware evaluation protocol.* Body-masked SSIM, lung-ROI error, a dense-region Dice and recall as a lesion proxy, and a VQ-GAN autoencoder ceiling that locates where lesions are lost.
+ *TB-domain fine-tuning and two clinical stress tests.* Fine-tuning with two views versus one view plus a synthesized lateral, and a quantified real-CXR domain gap with pre-processing that closes 52% of it.

*Novelty.* To our knowledge, this is the first study to measure voxel-level and lesion-level fidelity of a diffusion-based X-ray-to-CT model on TB patients against their own CT, and the first to quantify on the same cohort how much of the failure on real CXR comes from the input domain rather than from model capacity. The protocol turns "the image looks plausible" into three testable questions a clinician cares about: is the lung complete, is its shape right, and are the dense lesions still there.

#figure(
  placement: top,
  scope: "parent",
  framework-figure(),
  caption: [Overview of the proposed framework. A lung-aware pre-processed CT $y$ is projected into PA and lateral DRRs, which are back-projected, summed, and encoded into a dual-view condition $c_"dual"$. A frozen coarse stage synthesizes a 45° novel-view condition $c_45$. Only the fine latent U-Net $f_theta$ is fine-tuned on TB (M2), against the VQ-GAN code $z_0$ of $y$; the lesion weight $w$ is 1 everywhere in B0 and E1--E4 and up-weights dense regions in DVG-L (M5). Green dashed elements are our modifications: the DRR pre-processing hook (M3) and the single-view path in which the frozen coarse stage synthesizes the lateral view (M4). The lesion-aware protocol scores $hat(y)$ against $y$ inside body, lung, and dense-region masks. In real-CXR mode (Ⓐ), the PA DRR is replaced by a clinical CXR passed through framing alignment and CUT style translation. Ⓒ denotes channel concatenation; colored arrows mark distinct data flows and the red dashed line marks the training loss.],
) <fig:framework>

= Background and Related Work

== Radiological Spectrum of Pulmonary TB
@tab:clinical summarizes the findings that matter for ACF triage and what each modality shows. Consolidation and cavitation mark active disease; cavities in particular carry prognostic weight~@chen2025. These findings are the targets a useful pseudo-CT must preserve, which motivates the lesion-aware metrics in @sec:metrics.

#figure(
  placement: top,
  caption: [Key radiological findings of pulmonary TB and their visibility on CXR versus CT~@nachiappan2017 @nunes2025 @feyisa2023 @bangare2025],
  btable(
    columns: (1.7cm, 2.2cm, 1.85cm, 1.9cm),
    align: left,
    [Finding], [Clinical meaning], [CXR], [CT],
    [Consolidation (infiltrate)], [Airspace filling by inflammatory exudate; active disease], [Visible when extensive; margins blurred by overlap], [Segmental extent, air bronchograms],
    [Cavity], [Necrotic lesion draining to an airway; linked to treatment failure and transmission~@chen2025], [Small or thin-walled cavities may be missed~@bangare2025], [Wall thickness, satellite nodules, surrounding consolidation~@nunes2025],
    [Centrilobular nodules, tree-in-bud], [Endobronchial spread; active disease], [Rarely resolved], [Characteristic on thin-section CT],
    [Fibrosis, calcified granuloma], [Sequelae of healed disease], [Visible; can mimic activity], [Separates sequelae from active lesions],
  ),
) <tab:clinical>

== AI for TB Imaging
CAD for TB on CXR has matured from research prototypes to WHO-recommended tools~@who2021screening, with recent meta-analyses and community evaluations reporting high sensitivity at population-specific thresholds~@han2025 @scott2025 @sung2025. Deep learning for TB detection remains limited by training data and by weak lesion localization~@liu2024tpami @feyisa2023 @hansun2023. On CT, deep networks segment TB lesions across centres~@li2025mycoses and support diagnosis~@bangare2025 @ou2026. DeepPulmoTB released voxel-level CT masks of consolidation, cavity walls, and other TB lesions for joint segmentation and classification~@tan2024deeppulmo, and SwinUNeLCsT segments TB cavities from weak labels that state only the number and side of cavities~@tan2024swinunelcst. 3D Grad-CAM localizes the evidence of a 3D CNN classifier on lung CT without voxel labels~@bhavani2024gradcam. No CAD system, however, gives the screening clinician a 3D view of the lung from a radiograph.

== CT Reconstruction from Radiographs
X2CT-GAN first reconstructed chest CT from two orthogonal DRRs with an adversarial network~@ying2019. PerX2CT replaced orthogonal with perspective feature projection~@kyung2023perx2ct. DuoLift-GAN lifts both images and features to 3D and adds a lung-masked loss; it also showed that SSIM and PSNR favor large structures and are insensitive to intrapulmonary detail~@zhang2024duolift. X-Recon added a projective spatial transformer with multi-angle projection losses and validated diagnostic value by zero-shot pneumothorax segmentation of the reconstructed CT~@wang2026xrecon. XraySyn synthesizes novel radiographic views from a single radiograph through CT priors and a differentiable projector~@peng2021xraysyn. Diffusion models~@ho2020ddpm @rombach2022ldm @kazerouni2023, now common in cross-modality medical synthesis~@dayarathna2024, improved fidelity: DiffuX2CT uses tri-plane conditioning~@liu2024diffux2ct, AXON combines a Brownian-bridge stage with ControlNet refinement and trains on real X-ray pairs~@rath2026axon, and DVG-Diffusion guides a latent diffusion model with back-projected dual views and a synthesized novel view~@xie2026dvg. @tab:positioning positions our work.

#figure(
  placement: top,
  caption: [Positioning against representative X-ray-to-CT methods. Lesion = lesion-aware evaluation against the patient's CT],
  btable(
    columns: 5,
    align: (left, left, left, center, center),
    [Method], [Generator], [Cohort / target], [TB], [Lesion],
    [X2CT-GAN~@ying2019], [GAN], [LIDC chest], [--], [--],
    [PerX2CT~@kyung2023perx2ct], [CNN], [LIDC chest], [--], [--],
    [DuoLift~@zhang2024duolift], [GAN, lung mask], [LIDC chest], [--], [--],
    [X-Recon~@wang2026xrecon], [GAN + ProST], [Pneumothorax], [--], [--],
    [DiffuX2CT~@liu2024diffux2ct], [3D diffusion], [Lumbar spine], [--], [--],
    [DVG-Diff.~@xie2026dvg], [Latent diff.], [LIDC chest], [--], [--],
    [AXON~@rath2026axon], [BBDM + CtrlNet], [Chest, real pairs], [--], [--],
    [Lewis~@lewis2021], [GAN], [TB, classif. only], [✓], [--],
    [*Ours*], [Latent diff.], [TB Portals (5 ctry.)], [✓], [✓],
  ),
) <tab:positioning>

== The Synthetic-to-Real Gap
Reconstruction models train on DRRs because DRR--CT pairs are perfectly registered. Real CXRs differ in framing, contrast, burned-in labels, scatter, and detector response. Physics-based simulation with material decomposition, scatter estimation, and noise injection (DeepDRR) lets models trained on synthetic images transfer to clinical X-rays~@unberath2018deepdrr, and simulation with domain randomization narrows this gap for several X-ray tasks~@gao2023synthex, and unpaired translation such as contrastive unpaired translation (CUT)~@park2020cut can restyle real images toward the training domain. For CT reconstruction the gap has rarely been measured on paired clinical data~@rath2026axon.

= Materials

== TB Portals Cohort
TB Portals is a multinational, open-access resource of clinical, radiological, and genomic data from patients with largely drug-resistant TB~@rosenthal2017 @bui2023. We used the CT release of March 2026: 1,803 patients, 2,029 studies, and 3,514 series, of which 1,790 patients had readable DICOM. Patients came from Belarus (1,107), Romania (457), Ukraine (101), Azerbaijan (82), and other countries (56). Among 1,735 patients with radiologist annotations, 52% had infiltrates and 57% had cavities. A subset of 275 patients had a CXR acquired within $plus.minus$14 days of the CT. #todo[state TB Portals data-use agreement and ethics waiver wording]

== Data Characterization
To choose stratification attributes we computed Cramér's $V$ between patient attributes and image characteristics (radiological findings, severity, reconstruction kernel, slice thickness). Country dominated (@tab:cramer) because it is almost a proxy for scanner and protocol: kernel $V=0.81$, slice thickness $V=0.63$. All 82 Azerbaijani patients had only 10 mm slices.

#figure(
  placement: top,
  caption: [Mean Cramér's $V$ between patient attributes and image characteristics],
  btable(
    columns: 3,
    align: (left, center, left),
    [Attribute], [Mean $V$], [Strongest association],
    [Country], [*0.39*], [kernel 0.81; slice 0.63; infiltrate 0.41],
    [Drug resistance], [0.14], [severity score 0.24],
    [Age group], [0.13], [--],
    [Outcome], [0.12], [--],
    [Sex], [0.11], [--],
    [HIV status], [0.07], [--],
  ),
) <tab:cramer>

== Patient-Level Split
All studies of a patient were kept in the same split (184 patients had more than one study). The 275 paired patients were locked as the test set. Remaining candidates were split with country $times$ infiltrate stratification (15% validation, seed 42) after excluding patients without a CT folder, with unreadable headers, or whose thinnest series exceeded 5 mm. After series selection and quality control (@sec:prepro), the split was 1,087/196/275 (@tab:split). A 27-patient subset of validation ("smoke-val") was reserved for checkpoint selection, and validation results are reported on the other 169 patients to avoid selection bias.

#figure(
  placement: top,
  caption: [Final split by country. Train counts by country are before the 7 DRR quality-control rejections (all from train)],
  btable(
    columns: 6,
    align: (left, right, right, right, right, right),
    [Split], [Total], [Belarus], [Romania], [Ukraine], [Other],
    [Train], [1,087], [706], [284], [67], [37],
    [Validation], [196], [124], [51], [13], [8],
    [Test (paired)], [275], [217], [57], [0], [1],
  ),
) <tab:split>

= Methods

== Series Selection and Lung-Aware CT Pre-Processing <sec:prepro>
@fig:framework gives an overview of the framework. A study can hold up to 16 series. We kept one axial series per patient with $z$-coverage $>=$200 mm and slice thickness $<=$5 mm, ranked by $z$-coverage, absence of contrast, lung kernel, and slice thickness closest to 2.5 mm. Ranking coverage first changed the series of 115 patients, mostly Romanian, and raised the median coverage from 301 to 380 mm.

Pre-processing follows the DVG-Diffusion code: LPS reorientation, 1 mm isotropic resampling, a 320 mm cube crop, resizing to $256^3$, and HU clipping to $[-1024, 1476]$. We changed one step. The reference lung-center routine counts all low-attenuation voxels, including bowel and gastric gas, which pulls the cube 10--30 mm caudally and truncates the lung apex (#ref(<fig:cube>)a). We set the cube center $z_c$ to the middle of the axial slices whose lung area $A(z)$ exceeds 5% of the maximum,
$ z_c = 1/2 (min cal(Z) + max cal(Z)), quad cal(Z) = {z : A(z) > 0.05 thin A_max} $
If the lung still touches the cube border, the center moves to the lung bounding box and the cube side grows stepwise from 320 to 480 mm (#ref(<fig:cube>)b). After this rule no test lung is cut by the cube. Eleven test patients have lungs that were not fully scanned in the original CT; they stay in the test set and are analyzed separately.

#figure(
  placement: top,
  cube-figure(),
  caption: [Lung-aware cube centering (coronal schematic). (a) Abdominal and gastric gas pull the reference center caudally and the 320 mm cube cuts the apex. (b) Centering on slices with substantial lung area keeps the whole lung; the cube grows up to 480 mm when needed.],
) <fig:cube>

== DRR Generation
PA and lateral (90°) DRRs of $128 times 128$ pixels are rendered on the GPU from the $128^3$ volume (2.5 mm voxels) with the cone-beam ray-casting projector of DVG-Diffusion, in 5.4 ms per patient on an RTX 2080 Ti. Unlike DeepDRR~@unberath2018deepdrr, this projector models neither scatter, beam hardening, nor detector noise, which is one source of the real-CXR gap studied below. The stored CT is flipped along the craniocaudal axis so that the DRRs match the orientation of the LIDC training data (head up, heart on the image right); among the candidate flips this one gave the highest B0 SSIM. An automatic check rejects DRRs with NaNs, empty images, or outlying intensity; it removed seven training patients (abdominal CT, wrong field of view, or corrupted slices).

== Baseline: DVG-Diffusion as Released (B0)
DVG-Diffusion~@xie2026dvg operates in the latent space of a 3D VQ-GAN~@khader2023. The CT encoder $E_(c t)$ maps $y in RR^(128^3)$ to $z_0 in RR^(8 times 32^3)$ (codebook of 16,384 entries), normalized to $[-1,1]$. Each input view $I_v$ is min--max normalized, back-projected through the acquisition geometry, and the two back-projected volumes are summed and encoded:
$ c_"dual" = E_(b p) (sum_(v in {"PA", "LAT"}) cal(B)_v (cal(N)(I_v))) $
A frozen coarse U-Net $f_c$ predicts a coarse latent, which is decoded, re-projected at 45°, back-projected, and encoded into a novel-view condition $c_45 = E_45 (cal(B)_45 (cal(N)(cal(P)_45 (D_(c t)(f_c (c_"dual"))))))$. Diffusion uses a cosine schedule with $T=100$ steps, $q(z_t|z_0) = cal(N)(sqrt(macron(alpha)_t) thin z_0, (1-macron(alpha)_t) bold(I))$, and a fine U-Net predicts the clean latent directly:
$ hat(z)_0 = f_theta ([c_"dual", c_45, z_t], t), quad cal(L)_"lat" = EE_(t, z_0) norm(z_0 - hat(z)_0)_2^2 $
Sampling runs 100 ancestral steps and decodes $hat(y) = D_(c t)(hat(z)_0)$. B0 is the public LIDC checkpoint run unchanged on our DRRs; it is the reference for every comparison.

== TB-Adapted DVG: Modifications <sec:mods>
We keep the architecture, the latent space, and all pretrained weights, and change only what the TB setting requires (@tab:mods). All changes are opt-in switches that default to the released behavior; for the view switch we verified that the two-view path matches B0 within $6 times 10^(-8)$.

*M1: Data and geometry.* TB Portals volumes enter through the lung-aware pre-processing of @sec:prepro and the orientation flip above.

*M2: Fine-stage-only training.* The released trainer keeps the VQ-GANs and $f_c$ in the optimizer and freezes them only through `no_grad`. We set `requires_grad=False` on every module except $f_theta$ (134.5 M parameters), restart the step counter and learning-rate schedule at zero, and seed batch order, timesteps, and noise.

*M3: DRR pre-processing hook.* A transform $cal(T)$ is applied to each raw DRR before min--max normalization, on the fly during training and as stored files at evaluation, so that training and inference see identical inputs: $c_"dual" = E_(b p)(sum_v cal(B)_v (cal(N)(cal(T)(I_v))))$. $cal(T)$ is the identity for B0, E2, and E4 and percentile clipping plus unsharp masking (clip + USM) for E1 and E3.

*M4: Single-view mode.* When only a PA image exists, the lateral view is synthesized by the frozen coarse stage itself rather than by a separate 2D view-synthesis network such as XraySyn~@peng2021xraysyn:
$ tilde(I)_"LAT" = cal(P)_"LAT" (D_(c t) (f_c (E_(b p)(cal(B)_"PA" (cal(N)(I_"PA")))), t = 0)) $
and $c_"dual"$ is formed from $I_"PA"$ and $cal(N)(tilde(I)_"LAT")$. The 45° view is built as in B0, and only $f_theta$ adapts.

*M5: Lesion-weighted latent loss (DVG-L).* The uniform latent MSE gives lesions that fill a few percent of the lung almost no weight. We weight each latent voxel by the dense-region fraction of its $4^3$ receptive block:
$ w = 1 + alpha "AvgPool"_4 (bb(1)[D(y)]), quad cal(L)_w = EE[w dot.o (z_0 - hat(z)_0)^2] $
where $D(y)$ is the dense region of @sec:metrics and $w$ is broadcast over the 8 latent channels. $alpha=0$ recovers $cal(L)_"lat"$; DVG-L uses $alpha in {2,5,10}$ on the E2 recipe. Left--right mirroring is applied to $y$ and its lung mask together.

*M6: Training integrity.* Both RTX 2080 Ti cards (no ECC memory) produced intermittent silent read/compute errors under sustained load. A single faulty Adam step wrote isolated weights of $10^4$--$10^17$ (healthy $max|w| approx 2.6$) and destroyed the first clip + USM runs. We therefore (i) skip an update whose loss exceeds 20$times$ the median of the last 200 accepted losses; (ii) skip an update whose gradient norm exceeds 10$times$ its running median, after a float64 re-read that separates misreads from real spikes; (iii) every 25 steps, copy trainable weights, EMA, Adam state, and schedule to the CPU, compare them with the previous snapshot, and roll back if any change exceeds $max(20 thin eta dot 25, 10^(-3))$ or is non-finite, while frozen modules are restored from a CPU copy; (iv) reject any checkpoint with $max|w|>10$; and (v) keep a resumable state and pause 0.7 s per step on the card with the higher error rate. On a healthy run none of these guards fires.

#figure(
  placement: top,
  caption: [DVG-Diffusion as released (B0) versus our TB-adapted DVG],
  btable(
    columns: (1.45cm, 2.6cm, 3.85cm),
    align: left,
    [Component], [DVG-Diffusion (B0)], [TB-adapted DVG (ours)],
    [Training CT], [LIDC-IDRI (cancer screening)], [TB Portals, 1,087 patients],
    [CT cube], [320 mm, centered on all low-HU voxels], [Lung-aware center, 320--480 mm (M1)],
    [DRR input], [Raw, min--max], [Optional transform $cal(T)$ before min--max (M3)],
    [Views], [PA + lateral DRR], [PA + lateral, or PA + lateral synthesized by frozen $f_c$ (M4)],
    [Trainable], [Optimizer holds all modules], [$f_theta$ only; schedule restarts at 0 (M2)],
    [Loss], [Uniform latent MSE], [+ dense-region weight $w$ (M5)],
    [Robustness], [--], [Loss/gradient guards, CPU weight snapshot with rollback, checkpoint scan (M6)],
    [VQ lookup], [Full distance matrix (≈4 GB)], [Chunked nearest-code search (identical codes) to fit 11 GB],
    [Evaluation], [Whole-cube SSIM/PSNR], [Body, lung, dense-region metrics + AE ceiling],
  ),
) <tab:mods>

#figure(
  placement: top,
  caption: [Implementation details],
  btable(
    columns: (2.1cm, 5.8cm),
    align: left,
    [Component], [Setting],
    [CT pre-processing], [LPS, 1 mm isotropic, lung-aware cube 320--480 mm, $256^3 -> 128^3$ (2.5 mm), HU $[-1024, 1476] -> [0,1]$],
    [DRR], [Cone-beam, source--detector 1200, source--isocenter 1000 (nominal), detector $128^2$; PA and lateral],
    [Latent, diffusion], [VQ-GAN $arrow.b 4$, $8 times 32^3$, codebook $16,384 times 8$; cosine, $T=100$, $x_0$-prediction],
    [Trainable], [$f_theta$ (134.5 M) from non-EMA LIDC weights; $f_c$ (35.7 M), VQ-GANs frozen],
    [Optimizer], [Adam, LR $5 times 10^(-5)$, batch 2, cosine annealing ($T_max = 40$k, fixed in code), EMA 0.995, fp32, seed 0],
    [Selection], [40k steps, checkpoint every 5k; best mean rank of #diceD, $"MAE"_"lung"$, $"SSIM"_"body"$, LPIPS on smoke-val (27 patients)],
    [Hardware], [NVIDIA RTX 2080 Ti (11 GB); ≈33 steps/min, ≈19 h per run],
    [Inference], [3 sampling seeds (0, 1, 2) per patient],
  ),
) <tab:impl>

== Real-CXR Domain Bridge
Clinical CXRs show the shoulders to the upper abdomen, whereas DRRs cover only the 320 mm cube around the lung. The bridge first aligns the CXR framing to a DRR template, with a penalty on the zoom factor because unconstrained alignment over-enlarges the image, and then restyles it with CUT~@park2020cut trained without pairs. Removing burned-in labels was also tested.

== Lesion-Aware Evaluation Protocol <sec:metrics>
Metrics are computed in HU on the $128^3$ grid for each patient and seed. Let $M_b$ be the body mask (everything except outside air) and $M_l$ the lung mask (voxels below $-400$ HU inside the body), both from $y$. For a region $R$,
$ "MAE"_R = 1/(|R|) sum_(v in R) |hat(y)_v - y_v|, quad "PSNR"_R = 10 log_10 2500^2 / "MSE"_R $
where 2500 HU is the dynamic range of the model space. SSIM~@wang2004ssim is averaged inside $M_b$ because whole-cube SSIM rewards the air outside the body, and the choice of field of view alone shifted global PSNR by up to 7 dB in our data. LPIPS~@zhang2018lpips (AlexNet) is averaged over every fourth axial, coronal, and sagittal slice inside the body bounding box. Lung Dice compares $M_l$ of $y$ and $hat(y)$. As a lesion proxy we use the dense region inside the LungMask R231 lung~@hofmanninger2020 $L$, $D(x) = L inter {v : x_v > -600 thin "HU"}$, which captures consolidation-like and cavity-wall voxels, and report
$ "Dice"_"dense" = (2 |D(hat(y)) inter D(y)|) / (|D(hat(y))| + |D(y)|), quad "Rec"_"dense" = (|D(hat(y)) inter D(y)|) / (|D(y)|) $
Encoding and decoding $y$ through the frozen VQ-GAN without diffusion gives an upper bound ("AE ceiling") on what the latent space can represent. For real CXRs we report the gap closed by a pre-processing $x$, $G_x = (D_x - D_"CXR")\/(D_"DRR" - D_"CXR")$, where $D$ is lung Dice.

== Downstream Lesion Localization <sec:loc>
X-Recon checked the diagnostic value of reconstructed CT by segmenting it~@wang2026xrecon; we ask the same of TB lesions. TB Portals gives radiologist annotations of cavities and foci per lung sextant but no voxel masks, so localization is scored as sextant-level AUROC, first on $y$ and then, with the localizer unchanged, on $hat(y)$. Three localizers are compared: (i) a density baseline that ranks sextants by their dense-region fraction; (ii) 3D Grad-CAM~@bhavani2024gradcam maps of a 3D CNN trained to separate TB Portals CT from non-TB chest CT (NSCLC-Radiomics, NLST, Lung-PET-CT-Dx, COVID-CT-MD), used as weak pseudo-masks in the spirit of weakly supervised cavity segmentation~@tan2024swinunelcst; and (iii) a zone localizer trained on the sextant labels with per-zone density features and logistic regression. Voxel-level checks on DeepPulmoTB masks~@tan2024deeppulmo and on radiologist-verified ITK-SNAP masks of a test subset are planned. #todo[classifier architecture; align the classification split with the reconstruction split; number of annotated volumes]

= Experimental Design
*Study 1 (real CXR vs. DRR).* Before the final pipeline, the pretrained model was run on 266 paired patients with two frontal inputs: the real CXR (2a) and the DRR of the patient's CT (2b). The lateral input was the DRR in both arms, so absolute numbers are optimistic relative to field use.

*Study 2 (DRR pre-processing).* Pre-processing variants (@tab:prepro) were applied to validation DRRs and run through B0; the best two went to fine-tuning.

*Study 3 (fine-tuning).* Four configurations of the TB-adapted DVG (@tab:design) contrast pre-processing and the number of observed views against the B0 baseline. E1/E2 test 2D→3D reconstruction with two DRRs; E3/E4 mimic field use where only a frontal image exists. E1 and E3 were rerun with the M6 guards after their first runs were corrupted; only the reruns are reported. A control arm (E1b--E4b) added gradient clipping (norm 1.0) and initialization from the pretrained EMA weights. DVG-L then adds the lesion-weighted loss to the E2 recipe.

*Study 4 (held-out test and localization).* The best configuration is evaluated once on the 275 test patients with DRR and with real CXR input, followed by lesion localization (@sec:loc). #todo[pending]

#figure(
  placement: top,
  caption: [Experiment design. All fine-tuned runs share M1, M2, and M6],
  btable(
    columns: 5,
    align: (center, left, left, left, left),
    [Exp.], [Training], [DRR pre-proc. (M3)], [Views (M4)], [Loss],
    [B0], [none (LIDC)], [as in DVG], [PA + lat. DRR], [--],
    [E1], [TB fine-tune], [clip+USM (best \#1)], [PA + lat. DRR], [MSE],
    [E2], [TB fine-tune], [as in DVG (\#2)], [PA + lat. DRR], [MSE],
    [E3], [TB fine-tune], [clip+USM (\#1)], [PA + syn. lat.], [MSE],
    [E4], [TB fine-tune], [as in DVG (\#2)], [PA + syn. lat.], [MSE],
    [DVG-L], [TB fine-tune], [as in DVG], [PA + lat. DRR], [$cal(L)_w$ (M5)],
  ),
) <tab:design>

= Results

== The Real-CXR Domain Gap
Replacing the real CXR by the DRR raised lung Dice from 0.663 to 0.909, SSIM from 0.310 to 0.484, and lowered MAE from 237 to 134 HU. The largest source of failure on real CXR is therefore the input domain, not model capacity. @tab:gap ranks the bridge components. Removing burned-in labels did nothing; framing alignment mattered most. Alignment alone over-zoomed, and penalizing the zoom fixed it. Zoom penalty plus CUT closed 52% of the gap and cut the share of patients worse than raw CXR from 21.8% to 6.0%.

#figure(
  placement: top,
  caption: [Pretrained DVG on 266 paired patients with different frontal inputs. Gap closed $G_x$ is relative to 2a→2b],
  btable(
    columns: 3,
    align: (left, center, center),
    [Frontal input], [Lung Dice ↑], [Gap closed],
    [2a: real CXR], [0.663], [0%],
    [#h(1em)+ label removal], [0.665], [1%],
    [#h(1em)+ framing alignment], [0.741], [32%],
    [#h(1em)+ zoom 1.25], [0.749], [35%],
    [#h(1em)+ align., zoom penalty 0.4], [0.780], [47%],
    [#h(1em)+ align., zoom pen. 0.2, CUT], [*0.791*], [*52%*],
    [2b: DRR (upper bound)], [0.909], [100%],
  ),
) <tab:gap>

== Pretrained Baseline and DRR Pre-Processing
With the new CT pipeline, B0 reached body SSIM 0.504, lung MAE 129 HU, and lung Dice 0.912 on 196 validation patients (3 seeds). For reference, the DVG paper reports SSIM 0.679 on LIDC and our reproduction on 12 LIDC patients reached 0.588; SSIM definitions differ, so the comparison is indicative. Lung shape was correct, but cavities and infiltrates did not appear even with DRR input: a model trained on cancer-screening CT has no prior for TB lesions. DRR pre-processing moved B0 only slightly (@tab:prepro, @fig:scatter). Contrast normalization (CLAHE, Nyúl, BCET) lowered SSIM, USM and clipping slightly raised dense Dice, and 2D body masking broke the model. #todo[insert B0 on the 275-patient test set]

#figure(
  placement: top,
  caption: [DRR pre-processing on the frozen pretrained model (validation, 196 patients × 3 seeds). b = body, l = lung (MAE in HU), d = dense region (separate run). Variants within 0.001 are merged; USM = unsharp masking],
  btable(
    columns: 5,
    align: (left, center, center, center, center),
    [Variant], [$"SSIM"_"b"$ ↑], [$"MAE"_"l"$ ↓], [$"Dice"_"l"$ ↑], [$"Dice"_"d"$ ↑],
    [B0 (as in DVG)], [0.504], [129.4], [0.912], [0.365],
    [a1 clip, percentile 2--98], [0.502], [132.5], [0.911], [0.372],
    [a1 BCET, $e=0.4$], [0.491], [127.2], [0.904], [0.346],
    [a2 CLAHE], [0.488], [132.5], [0.909], [0.357],
    [a2 Nyúl normalization], [0.488], [132.6], [0.900], [0.356],
    [a3 Gaussian/median], [0.503], [129.8], [0.912], [0.364],
    [a4 USM, $k=0.3$], [0.505], [128.7], [0.913], [0.367],
    [a4 USM, $k=0.5$], [0.505], [128.6], [0.913], [0.368],
    [a5 JPEG $q$=90 / noise], [0.504], [129.4], [0.913], [0.365],
    [a6 2D body mask], [0.328], [210.1], [0.527], [--],
    [a6 3D body mask], [*0.506*], [131.0], [0.911], [0.365],
    [a7 clip + USM], [0.502], [132.0], [0.911], [*0.375*],
    [a7 combined], [0.492], [*126.4*], [0.903], [0.348],
  ),
) <tab:prepro>

#figure(
  placement: top,
  scatter-figure(),
  caption: [Trade-off between global structure ($"SSIM"_"body"$) and lesion proxy (#diceD) for DRR pre-processing on the frozen model (2D body mask omitted as an outlier). Contrast normalization costs SSIM without helping lesions; clipping plus USM gives the best lesion proxy.],
) <fig:scatter>

== TB-Domain Fine-Tuning
Fine-tuning with two views (E1, E2) raised body SSIM from 0.503 to 0.556 (+10.5%) and dense Dice from 0.366 to 0.393 (+7.4%) over B0, and lowered LPIPS from 0.178 to 0.146 and dense-region MAE from 396 to 378 HU (@tab:ft, @fig:bars). In a paired analysis on all 196 validation patients (3-seed means, bootstrap 95% CI), E2 improved SSIM by +0.054 [0.050, 0.058] for 196/196 patients and dense Dice by +0.027 [0.023, 0.031] for 172/196, while the lung MAE gain was small (−1.7 HU [−3.3, −0.2], Wilcoxon $p=0.04$). The gain held in every tertile of ground-truth lesion burden (B0 → E2 dense Dice: low 0.332 → 0.349, middle 0.343 → 0.373, high 0.419 → 0.454), but absolute values stayed low. After fine-tuning the two pre-processing choices were equivalent (dense Dice 0.392 vs. 0.393): the advantage of clip + USM on the frozen model did not survive training. Gradient clipping with EMA initialization (E2b, E4b) changed results only marginally. The single-view runs (E3, E4) fell far behind: SSIM 0.41, lung MAE 178 HU, lung Dice 0.86, worse than B0 with two DRRs. The DVG authors also report a large drop from two views to one on LIDC (SSIM 0.679 to 0.541)~@xie2026dvg; in our M4 mode the frozen $f_c$ additionally receives a single-view back-projection it never saw in training. #todo[Wilcoxon $p$ for the val-169 comparisons]

#figure(
  placement: top,
  caption: [Validation results (169 patients after removing smoke-val; selected checkpoint per run; 3 seeds). MAE in HU. Lung PSNR: B0 21.04, E2 21.40, E4 18.58 dB],
  text(size: 7pt, btable(
    columns: 8,
    inset: (x: 2.2pt, y: 2pt),
    align: (left, left, center, center, center, center, center, center),
    [Model], [Views], [$"SSIM"_"body"$↑], [$"MAE"_"lung"$↓], [$"Dice"_"lung"$↑], [LPIPS↓], [#diceD↑], [$"Rec"_"d"$↑],
    [B0 (DVG)], [2], [0.503], [129.2], [0.913], [0.178], [0.366], [0.384],
    [E1], [2], [*0.556*], [127.8], [*0.921*], [0.146], [0.392], [0.411],
    [E2], [2], [*0.556*], [*127.4*], [*0.921*], [*0.146*], [*0.393*], [*0.412*],
    [E3], [1+syn.], [0.408], [177.6], [0.862], [0.195], [0.308], [0.392],
    [E4], [1+syn.], [0.407], [177.7], [0.863], [0.196], [0.309], [0.391],
    table.hline(stroke: 0.4pt),
    [DVG-L $alpha$=2], [2], tbd, tbd, tbd, tbd, tbd, tbd,
    [DVG-L $alpha$=5], [2], tbd, tbd, tbd, tbd, tbd, tbd,
    [DVG-L $alpha$=10], [2], tbd, tbd, tbd, tbd, tbd, tbd,
  )),
) <tab:ft>

#figure(
  placement: top,
  bars-figure(),
  caption: [Validation results of B0 and E1--E4. Two-view fine-tuning helps every metric; a synthesized lateral view hurts every metric. The dashed line is the VQ-GAN autoencoder ceiling for dense-region Dice.],
) <fig:bars>

== Where Are the Lesions Lost?
@tab:ceiling decomposes the lesion proxy. The VQ-GAN autoencoder alone keeps dense Dice 0.709 and recall 0.653, whereas the best model reaches 0.393 and 0.412. Most lesion information is therefore lost in the conditional fine stage, not in the latent space. The latent loss is a uniform MSE over $8 times 32^3$ voxels in which lesions occupy a few percent, so it gives lesions little weight. DVG-L (M5) tests this directly: if no $alpha$ raises dense Dice by more than 0.01 while SSIM holds, the bottleneck is the conditioning ($c_"dual"$, $c_45$), not the objective. #todo[DVG-L runs pending (disk quota); per-country breakdown and sensitivity analysis without the 11 incompletely scanned test patients]

#figure(
  placement: top,
  caption: [Lesion-proxy decomposition on validation (169 patients)],
  btable(
    columns: 4,
    align: (left, center, center, center),
    [Configuration], [Views], [#diceD ↑], [$"Recall"_"dense"$ ↑],
    [B0 pretrained], [2], [0.366], [0.384],
    [E2 fine-tuned], [2], [0.393], [0.412],
    [E4 fine-tuned], [1 + syn.], [0.309], [0.391],
    [DVG-L (best $alpha$)], [2], tbd, tbd,
    [AE ceiling (VQ-GAN)], [--], [*0.709*], [*0.653*],
  ),
) <tab:ceiling>

== Held-Out Test Set: 3D Reconstruction
#todo[Run once, after all choices are frozen. Fill @tab:test and @fig:qual.]

#figure(
  placement: top,
  caption: [Held-out test set (275 patients, 3 seeds). #todo[pending]],
  text(size: 7pt, btable(
    columns: 7,
    inset: (x: 2.2pt, y: 2pt),
    align: (left, left, center, center, center, center, center),
    [Model], [Input], [$"SSIM"_"body"$], [$"MAE"_"lung"$], [$"Dice"_"lung"$], [#diceD], [$"Rec"_"dense"$],
    [B0], [2 DRR], tbd, tbd, tbd, tbd, tbd,
    [E2], [2 DRR], tbd, tbd, tbd, tbd, tbd,
    [E4], [1 + syn.], tbd, tbd, tbd, tbd, tbd,
    [E2 + bridge], [CXR + lat.], tbd, tbd, tbd, tbd, tbd,
    table.hline(stroke: 0.4pt),
    table.cell(colspan: 7)[_E2 by country_],
    [#h(0.5em)Belarus (217)], [2 DRR], tbd, tbd, tbd, tbd, tbd,
    [#h(0.5em)Romania (57)], [2 DRR], tbd, tbd, tbd, tbd, tbd,
  )),
) <tab:test>

#figure(
  placement: top,
  scope: "parent",
  qual-figure(),
  caption: [#todo[3D generation results.] Qualitative reconstructions on test patients with different lesion patterns. Show axial and coronal slices at the lesion level; outline GT dense regions on every column so that lesion preservation is visible.],
) <fig:qual>

== Lesion Localization on Ground-Truth and Reconstructed CT <sec:segres>
On ground-truth CT (@tab:seg), the TB/non-TB classifier separated the sources well (test AUROC 0.97--0.99 across variants), but part of this came from shortcuts: scanner noise alone reached AUROC 0.74--0.79 and lung contour alone about 0.73. Its Grad-CAM maps localized lesions above chance but below the density baseline and the upper-zone prior, so CAM was dropped as a pseudo-mask source. The trained zone localizer was the first method to beat the density baseline for cavities (+0.090, 95% CI 0.048--0.131); for foci the gain was not significant. These are the reference values that reconstructed CT must approach. #todo[verify all numbers against klasifikasi/LAPORAN\_eval.md and AUDIT\_hasil.md; run the localizers on $hat(y)$ and fill the right-hand columns and @fig:seg.]

#figure(
  placement: top,
  caption: [Sextant-level lesion localization (AUROC). Ground-truth CT: classification test split (240 patients). Reconstructed CT: #todo[pending]],
  btable(
    columns: 7,
    align: (left, center, center, center, center, center, center),
    table.cell(rowspan: 2, align: bottom)[Localizer],
    table.cell(colspan: 2)[GT CT $y$], table.cell(colspan: 2)[E2, 2 DRR], table.cell(colspan: 2)[E2, real CXR],
    [Foci], [Cavity], [Foci], [Cavity], [Foci], [Cavity],
    [Upper-zone prior (image-free)], [0.67], [0.77], tbd, tbd, tbd, tbd,
    [Density baseline (dense fraction)], [0.733], [0.764], tbd, tbd, tbd, tbd,
    [HU candidates + 3D Grad-CAM], [0.634], [0.706], tbd, tbd, tbd, tbd,
    [Zone localizer (density + LR)], [*0.753*], [*0.854*], tbd, tbd, tbd, tbd,
    header-rows: 2,
  ),
) <tab:seg>

#figure(
  placement: top,
  grid(columns: (1fr, 1fr), gutter: 6pt,
    phbox(2.0cm)[GT CT + sextant labels \ + zone-localizer map],
    phbox(2.0cm)[Reconstructed CT + same \ localizer map]),
  caption: [#todo[localization results.] Sextant lesion maps on ground-truth and reconstructed CT for a representative test patient with a cavity.],
) <fig:seg>

= Discussion

*Clinical reading of the results.* A pseudo-CT for TB screening is useful only if it adds what CXR lacks: the location, extent, and character of dense lesions and cavities~@nachiappan2017 @nunes2025. Our results separate two layers of fidelity. The anatomical layer, lung shape and volume, is already good (lung Dice above 0.91) and transfers from cancer-screening data without TB training. The lesion layer is not: the best model recovers about 41% of dense-region voxels, against 65% for the autoencoder ceiling. A clinician must therefore not read the absence of a lesion in the current pseudo-CT as the absence of disease. At this stage the reconstruction can support orientation and communication, not exclusion.

*What the novelty changes.* Global metrics alone would have rated E2 a clear success (+10.5% SSIM). The lesion-aware protocol shows that the gain in structure is larger than the gain in lesions, and the autoencoder ceiling shows where to act: on the conditional fine stage and its loss, not on the latent space. DuoLift-GAN reached the same conclusion about SSIM and PSNR on LIDC~@zhang2024duolift; our protocol adds a lesion-specific target and a ceiling. The lesion-weighted loss (M5) is the first test of this diagnosis; training the coarse stage on TB, so that the 45° and synthesized lateral views come from a TB-aware model, is the second.

*Training integrity.* Silent GPU errors corrupted four of eight fine-tuning runs; without the weight check (M6) two of them would have been reported as "diverged" recipes.

*Implications for ACF.* The single-view results argue that a lateral projection is worth acquiring when pseudo-CT is intended; portable ACF workflows usually acquire only a PA image~@srivastava2026 @kaku2024. The real-CXR study shows that half of the domain gap is a geometric framing problem that simple, auditable pre-processing can fix before any learned adaptation.

*Limitations.* (i) In Study 1 the lateral input came from the patient's CT, so the numbers are optimistic. (ii) The test set holds only Belarusian and Romanian patients plus one other, so generalization to other countries, including Indonesian scanners and portable detectors, is untested. (iii) Dense-region Dice is a proxy; true lesion-level evaluation needs physician annotations (@sec:segres). (iv) Infiltrate labels come from TB Portals study-level annotations, and part of the between-country difference may reflect site annotation habits. (v) Only DVG-Diffusion was adapted; other generators were not retrained on TB. (vi) The coarse stage and VPGE encoders remain LIDC-trained, which limits the single-view mode. (vii) Checkpoints were selected on 27 validation patients that are excluded from the reported validation numbers, but test results are still pending.

= Conclusion
We built a reproducible TB Portals CT pipeline, from characterization to DRRs, with patient-level splits and no lung truncation, and used it to adapt a dual-view guided diffusion model to pulmonary TB. The pretrained model reconstructs TB lung shape from DRRs (lung Dice 0.912) but not TB lesions. Real CXR input degrades performance mainly through framing, and pre-processing recovers 52% of the gap. Two-view TB fine-tuning raises body SSIM to 0.556 and dense-region Dice to 0.393, still far below the 0.709 autoencoder ceiling, and a synthesized lateral view is not yet usable. The TB-adapted DVG adds a lesion-weighted latent loss and guards that make fine-tuning reliable on consumer GPUs. Future work completes the lesion-weighted runs, trains the coarse stage on TB, evaluates lesion localization on reconstructed CT against radiologist annotations, and adapts clinical and portable CXR to the DRR domain.

#heading(numbering: none)[Data and Code Availability]
TB Portals data are available to registered users under the TB Portals data-use agreement~@rosenthal2017. #todo[code repository link]

#heading(numbering: none)[Acknowledgment]
#todo[TB Portals acknowledgment text (required wording), lab / GPU support, supervisor.]

