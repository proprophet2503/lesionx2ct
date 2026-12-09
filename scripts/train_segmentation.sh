#!/usr/bin/env bash
# Train the segmentation (command 2 of 3): anatomy, candidate features, nested leave-one-case-out evaluation and the
# final component filter.
#
# Usage: scripts/train_segmentation.sh --data-dir DIR --out-dir DIR [--seed 0] [--gpu 0|cpu]
#            [--anatomy totalsegmentator|dir|none] [--config configs/segmentation.yaml] [--set KEY=VALUE [KEY=VALUE]]
# Input:  DIR/<case>/ct.nii.gz and DIR/<case>/label.nii.gz (0 background, 1 lesion, 2 cavity), at least 3 cases
# Result: OUT/seg_model.pkl (input of run_pipeline.sh), OUT/loco.csv and OUT/loco_summary.txt (nested LOCO scores)
set -euo pipefail
source "$(dirname "$0")/common.sh"
DATA=""; OUT=""; SEED=0; GPU=0; ANAT=""; CFG=$ROOT/configs/segmentation.yaml; SETS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir) DATA=$2; shift ;;
    --out-dir) OUT=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --gpu) GPU=$2; shift ;;
    --anatomy) ANAT=$2; shift ;;
    --config) CFG=$2; shift ;;
    --set) shift; while [[ $# -gt 0 && $1 != --* ]]; do SETS+=("$1"); shift; done; continue ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
[[ -n $DATA && -n $OUT ]] || die "--data-dir and --out-dir are required (see --help)"
need_python "$PY_SEG" seg
set_gpu "$GPU"
ARGS=(--config "$CFG" --data-dir "$DATA" --out-dir "$OUT" --seed "$SEED" --set "anatomy.device=$TS_DEVICE" "${SETS[@]}")
[[ -n $ANAT ]] && ARGS=(--anatomy "$ANAT" "${ARGS[@]}")
run "$PY_SEG" -m lesionx2ct.seg.train "${ARGS[@]}"
log "segmentation model: $OUT/seg_model.pkl"
