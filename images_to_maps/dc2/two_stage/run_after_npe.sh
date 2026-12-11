#!/usr/bin/env bash
# Two-stage plan, step 4, run unattended once the cross-fitted NPE folds finish training:
#   0. wait for the training PIDs to exit; check both runs reached the last epoch; copy each
#      fold's best-val checkpoint to ${OUT}/npe_checkpoints (with sha256);
#   1. crossval_npe_folds (both NPEs on both val tracts; second free GPU) -- in parallel with
#   2. cache_npe_summaries (out-of-fold summaries for every tract; first free GPU,
#      preferring 2 then 6, the training GPUs);
#   3. build_mosaic_summaries, then check_npe_summaries.
# Stops at the first failure. Writes ${OUT}/after_npe.{DONE,FAILED}.
#
# Usage (from the repo root):
#   nohup setsid bash images_to_maps/dc2/two_stage/run_after_npe.sh <pid A> <pid B> \
#       > images_to_maps/results/dc2/two_stage/mosaic/logs/after_npe.log 2>&1 &
set -euo pipefail
[[ -x .venv/bin/python && -d images_to_maps ]] || { echo "run from the repo root"; exit 1; }

PID_A=$1
PID_B=$2
GPU_PREFER=${GPU_PREFER:-"2 6 0 1 3 4 5 7"}  # our training GPUs first
GPU_FREE_MIB=${GPU_FREE_MIB:-200}  # a GPU is free if it uses less memory and runs no process
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices
LAST_EPOCH=${LAST_EPOCH:-79}  # "any" skips the check (testing only)
DRY_RUN=${DRY_RUN:-0}  # 1: stop after copying the checkpoints (testing only)
PY=${PY:-$(pwd)/.venv/bin/python}
NPE=${NPE:-images_to_maps/results/dc2/npe}
RUN=crossfit3_%s_512_True_False_cosine80
OUT=${OUT:-images_to_maps/results/dc2/two_stage/mosaic}
CKPTS=$OUT/npe_checkpoints
LOGS=$OUT/logs

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; echo "$(date '+%F %T') $*" > "$OUT/after_npe.FAILED"; exit 1; }
# First free GPU in GPU_PREFER order, skipping those in $1; waits (re-checking every 5 min)
# until one is free.
pick_gpu() {
    local skip=" ${1:-} " busy g
    while true; do
        busy=" $(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u | while read -r b; do
            nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v b="$b" '$2 == b {print $1}'
        done | tr '\n' ' ') "
        for g in $GPU_PREFER; do
            [[ "$skip" == *" $g "* || "$busy" == *" $g "* ]] && continue
            used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
            if (( used < GPU_FREE_MIB )); then echo "$g"; return; fi
        done
        log "no free GPU; waiting" >&2
        sleep 300
    done
}

trap 'fail "line $LINENO exited with status $?"' ERR

rm -f "$OUT/after_npe.DONE" "$OUT/after_npe.FAILED"
log "waiting for NPE training PIDs $PID_A $PID_B"
while kill -0 "$PID_A" 2>/dev/null || kill -0 "$PID_B" 2>/dev/null; do sleep 60; done
log "both training processes have exited"

mkdir -p "$CKPTS"
declare -A BEST
for f in A B; do
    dir=$NPE/$(printf "$RUN" "$f")/checkpoints
    epoch=$("$PY" -c "import torch; print(torch.load('$dir/latest.ckpt', map_location='cpu', weights_only=False)['epoch'])")
    [[ "$LAST_EPOCH" == any || "$epoch" == "$LAST_EPOCH" ]] || fail "fold $f stopped at epoch $epoch, not $LAST_EPOCH"
    shopt -s nullglob
    bests=("$dir"/encoder_epoch=*.ckpt)
    shopt -u nullglob
    [[ ${#bests[@]} -eq 1 ]] || fail "fold $f: ${#bests[@]} best checkpoints in $dir"
    src=${bests[0]}
    dst=$CKPTS/npe_${f}_$(basename "$src" | tr '=' '_')
    cp -p "$src" "$dst"
    [[ "$(sha256sum < "$src")" == "$(sha256sum < "$dst")" ]] || fail "copy of $src differs"
    sha256sum "$dst" >> "$CKPTS/SHA256SUMS"
    BEST[$f]=$dst
    log "fold $f: finished epoch $epoch; best checkpoint $(basename "$src") -> $dst"
done
GPU_A=$(pick_gpu)
GPU_B=$(pick_gpu "$GPU_A")
log "free GPUs chosen: $GPU_A (summaries), $GPU_B (cross-evaluation)"
if [[ "$DRY_RUN" == 1 ]]; then log "dry run: stopping before step 1"; exit 0; fi
CK="summaries.checkpoints.A=${BEST[A]} summaries.checkpoints.B=${BEST[B]}"

log "step 1: crossval_npe_folds on GPU $GPU_B (background)"
CUDA_VISIBLE_DEVICES=$GPU_B "$PY" -m images_to_maps.dc2.two_stage.crossval_npe_folds $CK \
    > "$LOGS/crossval_npe_folds.log" 2>&1 &
CV_PID=$!

log "step 2: cache_npe_summaries on GPU $GPU_A"
CUDA_VISIBLE_DEVICES=$GPU_A "$PY" -m images_to_maps.dc2.two_stage.cache_npe_summaries $CK \
    > "$LOGS/cache_npe_summaries.log" 2>&1
log "step 2 done: $(ls "$OUT/npe_summaries" | wc -l) tract files"

wait "$CV_PID" || fail "crossval_npe_folds failed (see $LOGS/crossval_npe_folds.log)"
log "step 1 done: $(grep 'fold balance' "$LOGS/crossval_npe_folds.log" | tail -n 1)"

log "step 3: build_mosaic_summaries"
"$PY" -m images_to_maps.dc2.two_stage.build_mosaic_summaries \
    > "$LOGS/build_mosaic_summaries.log" 2>&1
log "step 3: check_npe_summaries"
"$PY" -m images_to_maps.dc2.two_stage.check_npe_summaries \
    > "$LOGS/check_npe_summaries.log" 2>&1

echo "$(date '+%F %T') checkpoints: ${BEST[A]} ${BEST[B]}" > "$OUT/after_npe.DONE"
log "all steps done"
