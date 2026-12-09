#!/usr/bin/env bash
# Full pipeline (command 3 of 3): frontal + lateral view -> reconstructed CT (NIfTI) -> label map (NIfTI, 0 background,
# 1 lesion, 2 cavity).
#
# Usage: scripts/run_pipeline.sh --frontal FILE --lateral FILE --recon-model FILE --seg-model FILE --out-dir DIR
#            [--pretrained weights/dvg/DVG_Diffusion.pt] [--seed 0] [--gpu 0|cpu]
#            [--anatomy totalsegmentator|none] [--lung lungmask|threshold]
# Views: .npy (raw DRR from prepare_data.sh), .png/.jpg/.tif, .nii.gz or .dcm, in the DRR orientation of the paper.
# Output: OUT/ct_reconstructed.nii.gz (HU, 128^3) and OUT/labels.nii.gz (same grid).
# Note: the paper evaluates the reconstruction (on DRRs) and the segmentation (on real CT) separately. Segmenting a
# reconstructed CT, and reconstructing from real radiographs, are not evaluated: treat the output as a demonstration.
set -euo pipefail
source "$(dirname "$0")/common.sh"
FR=""; LA=""; RM=""; SM=""; OUT=""; W=$ROOT/weights/dvg/DVG_Diffusion.pt; SEED=0; GPU=0; ANAT=""; LUNG=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --frontal) FR=$2; shift ;;
    --lateral) LA=$2; shift ;;
    --recon-model) RM=$2; shift ;;
    --seg-model) SM=$2; shift ;;
    --out-dir) OUT=$2; shift ;;
    --pretrained) W=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --gpu) GPU=$2; shift ;;
    --anatomy) ANAT=$2; shift ;;
    --lung) LUNG=$2; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
[[ -n $FR && -n $LA && -n $RM && -n $SM && -n $OUT ]] || \
  die "--frontal, --lateral, --recon-model, --seg-model and --out-dir are required (see --help)"
for f in "$FR" "$LA" "$RM" "$SM" "$W"; do [[ -e $f ]] || die "$f not found"; done
need_python "$PY_RECON" recon
need_python "$PY_SEG" seg
set_gpu "$GPU"
mkdir -p "$OUT"

run "$PY_RECON" -m lesionx2ct.recon.infer --frontal "$FR" --lateral "$LA" --model "$RM" --pretrained "$W" \
  --out "$OUT/ct_reconstructed.nii.gz" --seed "$SEED" --device "$DEVICE"
ARGS=(--ct "$OUT/ct_reconstructed.nii.gz" --model "$SM" --out "$OUT/labels.nii.gz" --device "$TS_DEVICE")
[[ -n $ANAT ]] && ARGS+=(--anatomy "$ANAT")
[[ -n $LUNG ]] && ARGS+=(--lung "$LUNG")
[[ ${ANAT:-totalsegmentator} == totalsegmentator ]] && ARGS+=(--anatomy-dir "$OUT/anatomy")
run "$PY_SEG" -m lesionx2ct.seg.segment "${ARGS[@]}"
log "done: $OUT/ct_reconstructed.nii.gz and $OUT/labels.nii.gz"
