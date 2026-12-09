#!/usr/bin/env bash
# End-to-end smoke test of the three commands on tiny synthetic phantoms (CPU, a few minutes). It checks that the code
# runs, not that it learns: the "pretrained" weights are random and every run takes a handful of steps.
#
# Usage: scripts/smoke_test.sh [--work-dir smoke_runs] [--gpu cpu|0] [--keep]
# Needs the environments from scripts/setup_env.sh (setup_env.sh --cpu is enough).
set -euo pipefail
source "$(dirname "$0")/common.sh"
WORK=$ROOT/smoke_runs; GPU=cpu; KEEP=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --work-dir) WORK=$(realpath -m "$2"); shift ;;
    --gpu) GPU=$2; shift ;;
    --keep) KEEP=1 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
need_python "$PY_RECON" recon
need_python "$PY_SEG" seg
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
rm -rf "$WORK"; mkdir -p "$WORK"
S=$ROOT/scripts
SMOKE=$ROOT/configs/smoke
START=$(date +%s)

log "1/6 synthetic data and random stand-in weights"
run "$PY_RECON" -m lesionx2ct.data.synthetic recon --out "$WORK/recon_data" --n 8 --size 64 --spacing 2.5
run "$PY_SEG" -m lesionx2ct.data.synthetic seg --out "$WORK/seg_data" --n 4 --size 64 --spacing 1.25
run "$PY_RECON" -m lesionx2ct.data.synthetic pretrained --config "$SMOKE/reconstruction.yaml" --out "$WORK/pretrained.pt"

log "2/6 prepare_data.sh"
run "$S/prepare_data.sh" --data-dir "$WORK/recon_data" --gpu "$GPU" --val-fraction 0.25 --n-selection 1 \
  --workers 2 --lung threshold --projector torch --cube-mm 160 --out-size 64 --size 32

log "3/6 train_reconstruction.sh (command 1)"
run "$S/train_reconstruction.sh" --data-dir "$WORK/recon_data" --out-dir "$WORK/recon_run" --gpu "$GPU" \
  --config "$SMOKE/reconstruction.yaml" --pretrained "$WORK/pretrained.pt" --evaluate --set model.projector=torch

log "4/6 train_segmentation.sh (command 2)"
run "$S/train_segmentation.sh" --data-dir "$WORK/seg_data" --out-dir "$WORK/seg_run" --gpu "$GPU" \
  --anatomy dir --config "$SMOKE/segmentation.yaml"

log "5/6 run_pipeline.sh (command 3)"
SUBJ=$(head -n 1 "$WORK/recon_data/splits/val.txt")
run "$S/run_pipeline.sh" --frontal "$WORK/recon_data/drr/${SUBJ}_frontal.npy" \
  --lateral "$WORK/recon_data/drr/${SUBJ}_lateral.npy" --recon-model "$WORK/recon_run/model_selected.pt" \
  --seg-model "$WORK/seg_run/seg_model.pkl" --pretrained "$WORK/pretrained.pt" --out-dir "$WORK/pipeline" \
  --gpu "$GPU" --anatomy none --lung threshold

log "6/6 checks (and the segmentation alone on a synthetic CT with known lesions)"
run "$PY_SEG" -m lesionx2ct.seg.segment --ct "$WORK/seg_data/case_00/ct.nii.gz" --model "$WORK/seg_run/seg_model.pkl" \
  --out "$WORK/seg_case_00.nii.gz" --anatomy dir --anatomy-dir "$WORK/seg_data/case_00/anatomy" \
  --lung "$WORK/seg_data/case_00/lung.nii.gz"
"$PY_SEG" - "$WORK" <<'PY'
import sys, numpy as np, SimpleITK as sitk
w = sys.argv[1]
ct = sitk.ReadImage(f"{w}/pipeline/ct_reconstructed.nii.gz")
lab = sitk.ReadImage(f"{w}/pipeline/labels.nii.gz")
a, l = sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(lab)
assert a.shape == l.shape == (32, 32, 32), (a.shape, l.shape)
assert set(np.unique(l).tolist()) <= {0, 1, 2}, np.unique(l)
assert -1024 <= a.min() and a.max() <= 1476
print(f"reconstructed CT {a.shape}, HU {a.min()} to {a.max()}, labels {sorted(np.unique(l).tolist())}")
s = sitk.GetArrayFromImage(sitk.ReadImage(f"{w}/seg_case_00.nii.gz"))
r = sitk.GetArrayFromImage(sitk.ReadImage(f"{w}/seg_data/case_00/label.nii.gz"))
assert set(np.unique(s).tolist()) == {0, 1, 2}, np.unique(s)
d = 2 * ((s > 0) & (r > 0)).sum() / ((s > 0).sum() + (r > 0).sum())
print(f"synthetic case_00: labels {sorted(np.unique(s).tolist())}, lesion Dice vs phantom {d:.3f} (training case)")
print(open(f"{w}/seg_run/loco_summary.txt").read().strip())
PY
log "smoke test passed in $(( $(date +%s) - START )) s"
if [[ $KEEP == 0 ]]; then rm -rf "$WORK"; else log "outputs kept in $WORK"; fi
