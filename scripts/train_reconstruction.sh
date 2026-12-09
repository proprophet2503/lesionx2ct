#!/usr/bin/env bash
# Train the reconstruction (command 1 of 3) and select its checkpoint.
#
# Usage: scripts/train_reconstruction.sh --data-dir DIR --out-dir DIR [--variant lesionx2ct|lite] [--seed 0]
#            [--gpu 0|cpu] [--pretrained weights/dvg/DVG_Diffusion.pt] [--config configs/reconstruction.yaml]
#            [--evaluate] [--set KEY=VALUE [KEY=VALUE]]
# lesionx2ct (default): coarse stage (40k steps, G_z at t = 0) -> select -> fine stage (40k steps, alpha 5,
#   lambda_seg 0.05, lambda_proj 0.005) -> select.  lite: fine stage only (alpha 5).
# Result: OUT/model_selected.pt (the selected fine-stage checkpoint, input of run_pipeline.sh).
# --evaluate also scores the selected model on the validation subjects that were not used for selection (3 sampling
# seeds), as in the paper. Runs are resumable: rerun the same command after an interruption.
set -euo pipefail
source "$(dirname "$0")/common.sh"
DATA=""; OUT=""; VARIANT=lesionx2ct; SEED=0; GPU=0; W=$ROOT/weights/dvg/DVG_Diffusion.pt
CFG=$ROOT/configs/reconstruction.yaml; EVAL=0; SETS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir) DATA=$2; shift ;;
    --out-dir) OUT=$2; shift ;;
    --variant) VARIANT=$2; shift ;;
    --seed) SEED=$2; shift ;;
    --gpu) GPU=$2; shift ;;
    --pretrained) W=$2; shift ;;
    --config) CFG=$2; shift ;;
    --evaluate) EVAL=1 ;;
    --set) shift; while [[ $# -gt 0 && $1 != --* ]]; do SETS+=("$1"); shift; done; continue ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) die "unknown argument $1 (see --help)" ;;
  esac
  shift
done
[[ -n $DATA && -n $OUT ]] || die "--data-dir and --out-dir are required (see --help)"
[[ -f $W ]] || die "pretrained weights $W not found (scripts/setup_env.sh downloads them)"
need_python "$PY_RECON" recon
set_gpu "$GPU"
mkdir -p "$OUT"
SET_ARGS=(); [[ ${#SETS[@]} -gt 0 ]] && SET_ARGS=(--set "${SETS[@]}")
COMMON=(--config "$CFG" --variant "$VARIANT" --data-dir "$DATA" --pretrained "$W" --seed "$SEED" --device "$DEVICE")

COARSE=()
if [[ $VARIANT == lesionx2ct ]]; then
  C=$OUT/coarse_seed$SEED
  if [[ ! -f $C/selected.pt ]]; then
    run "$PY_RECON" -m lesionx2ct.recon.train "${COMMON[@]}" --stage coarse --out-dir "$C" "${SET_ARGS[@]}"
    run "$PY_RECON" -m lesionx2ct.recon.selection --run-dir "$C" --data-dir "$DATA" --pretrained "$W" --device "$DEVICE"
  fi
  COARSE=(--coarse-ckpt "$C/selected.pt")
fi
F=$OUT/fine_seed$SEED
if [[ ! -f $F/selected.pt ]]; then
  run "$PY_RECON" -m lesionx2ct.recon.train "${COMMON[@]}" --stage fine --out-dir "$F" "${COARSE[@]}" "${SET_ARGS[@]}"
  run "$PY_RECON" -m lesionx2ct.recon.selection --run-dir "$F" --data-dir "$DATA" --pretrained "$W" --device "$DEVICE"
fi
cp "$F/selected.pt" "$OUT/model_selected.pt"
log "selected $(cat "$F/selected.txt") -> $OUT/model_selected.pt"

if [[ $EVAL == 1 ]]; then
  run "$PY_RECON" -m lesionx2ct.recon.evaluate --model "$OUT/model_selected.pt" --pretrained "$W" --data-dir "$DATA" \
    --list "$DATA/splits/val.txt" --exclude "$DATA/splits/selection.txt" --seeds 0 1 2 --out "$OUT/eval_val" \
    --device "$DEVICE"
fi
