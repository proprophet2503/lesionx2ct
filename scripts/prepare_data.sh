#!/usr/bin/env bash
# Prepare reconstruction data: CT -> HDF5 cubes, patient-level splits, LungMask lung masks, DRR pairs.
#
# Usage: scripts/prepare_data.sh --data-dir DIR [--gpu 0|cpu] [--metadata CSV] [--strata COL [COL]]
#            [--val-fraction F] [--n-selection 27] [--workers 3] [--lung lungmask|threshold] [--projector dvg|torch]
#            [--cube-mm 320] [--out-size 256] [--size 128]
# Input:  DIR/ct/<subject>.nii.gz (HU) or DIR/ct/<subject>/ (DICOM series), optional DIR/subjects.csv (see README)
# Output: DIR/h5/, DIR/qc.csv, DIR/splits/{train,val,test,selection}.txt, DIR/lung/ (train, val), DIR/drr/ (val)
# The test split gets no lung masks and no DRRs here: keep it untouched until every choice is frozen.
set -euo pipefail
source "$(dirname "$0")/common.sh"
DATA=""; GPU=0; META=""; STRATA=(); VALF=""; NSEL=27; WORKERS=3; LUNG=lungmask; PROJ=dvg
CUBE=320; OUTSZ=256; SIZE=128
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir) DATA=$2; shift ;;
    --gpu) GPU=$2; shift ;;
    --metadata) META=$2; shift ;;
    --strata) shift; while [[ $# -gt 0 && $1 != --* ]]; do STRATA+=("$1"); shift; done; continue ;;
    --val-fraction) VALF=$2; shift ;;
    --n-selection) NSEL=$2; shift ;;
    --workers) WORKERS=$2; shift ;;
    --lung) LUNG=$2; shift ;;
    --projector) PROJ=$2; shift ;;
    --cube-mm) CUBE=$2; shift ;;
    --out-size) OUTSZ=$2; shift ;;
    --size) SIZE=$2; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
[[ -n $DATA ]] || die "--data-dir is required (see --help)"
[[ -d $DATA/ct ]] || die "$DATA/ct not found: put one CT per subject there"
need_python "$PY_RECON" recon
set_gpu "$GPU"

run "$PY_RECON" -m lesionx2ct.data.ct_to_hdf5 --data-dir "$DATA" --workers "$WORKERS" --cube-mm "$CUBE" --out-size "$OUTSZ"
ARGS=(--data-dir "$DATA" --n-selection "$NSEL")
[[ -n $META ]] && ARGS+=(--metadata "$META")
[[ -n $VALF ]] && ARGS+=(--val-fraction "$VALF")
[[ ${#STRATA[@]} -gt 0 ]] && ARGS+=(--strata "${STRATA[@]}")
run "$PY_RECON" -m lesionx2ct.data.splits "${ARGS[@]}"
run "$PY_RECON" -m lesionx2ct.data.lung_mask --data-dir "$DATA" --lists "$DATA/splits/train.txt" "$DATA/splits/val.txt" \
  --size "$SIZE" --cube-mm "$CUBE" --backend "$LUNG"
run "$PY_RECON" -m lesionx2ct.data.drr --data-dir "$DATA" --lists "$DATA/splits/val.txt" --size "$SIZE" \
  --projector "$PROJ" --device "$DEVICE"
log "data ready in $DATA"
