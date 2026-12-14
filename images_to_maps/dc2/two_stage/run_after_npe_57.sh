#!/usr/bin/env bash
# Two-stage plan on the 57-tract layout (dc2_57), run unattended once the stage-1 summaries pass
# (cache_npe_summaries) and the crop noise scan finish:
#   B. build_mosaic_summaries; check_mosaic_truth (gate: native agreement); check_npe_summaries
#      (report only); build_bad_tiles; check_field_flow_data (gate);
#   C. two stage-2 field-flow runs in parallel on idle GPUs (early stopping, patience 10):
#      the baseline (64-tile windows, base_c 64, dropout 0.1, weight decay 1e-4, batch 64) and a
#      regularized run (base_c 32, dropout 0.3, weight decay 1e-2), as the 34-tract runs
#      mosaic_w64_l4_b64 and mosaic_w64_l4_b64_c32_do0.3_wd1e-2.
# Stops at the first failure. Writes ${OUT}/after_npe.{DONE,FAILED}.
#
# Usage (from the repo root):
#   nohup setsid bash images_to_maps/dc2/two_stage/run_after_npe_57.sh <summaries pid> <scan pid> \
#       > images_to_maps/results/dc2/two_stage/mosaic57/logs/after_npe.log 2>&1 &
set -euo pipefail
[[ -x .venv/bin/python && -d images_to_maps ]] || { echo "run from the repo root"; exit 1; }

PID_SUMMARIES=$1
PID_SCAN=$2
GPU_PREFER=${GPU_PREFER:-"5 7 6 4 3 2 1 0"}
GPU_FREE_MIB=${GPU_FREE_MIB:-200}  # a GPU is free if it uses less memory and runs no process
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices
PY=${PY:-$(pwd)/.venv/bin/python}
OUT=images_to_maps/results/dc2/two_stage/mosaic57
CKPT=$OUT/npe_checkpoints/npe_E_encoder_epoch_64.ckpt
LOGS=$OUT/logs
N_TRACTS=52
MIN_R_TRUTH=0.99  # check_mosaic_truth: r of mosaic vs native truth (34-tract layout: >= 0.9937)
MAX_PSI_DIFF_DEG=1.0  # check_mosaic_truth: fitted shear rotation vs psi
MAX_BAD_FRACTION=0.10  # build_bad_tiles: stop if more of any region's tiles are flagged
FF_COMMON="data.batch_size=64"
FF_RUNS=(
    "mosaic57_w64_l4_b64|"
    "mosaic57_w64_l4_b64_c32_do0.3_wd1e-2|module.base_c=32 module.dropout=0.3 module.weight_decay=1e-2"
)

log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; echo "$(date '+%F %T') $*" > "$OUT/after_npe.FAILED"; exit 1; }
# First free GPU in GPU_PREFER order, skipping those in $1; waits (re-checking every 5 min)
# until one is free.
pick_gpu() {
    local skip=" ${1:-} " busy g used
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
log "waiting for the summaries pass ($PID_SUMMARIES) and the noise scan ($PID_SCAN)"
while kill -0 "$PID_SUMMARIES" 2>/dev/null || kill -0 "$PID_SCAN" 2>/dev/null; do sleep 60; done
log "both have exited"

# --- Phase A outputs
grep -q "SCAN DONE" "$LOGS/scan_crop_noise.log" || fail "noise scan did not finish"
! grep -q "Traceback" "$LOGS/cache_npe_summaries.log" || fail "summaries pass raised"
SHA=$(sha256sum < "$CKPT" | cut -d' ' -f1)
"$PY" - "$OUT" "$SHA" "$N_TRACTS" <<'EOF' || fail "phase A outputs"
import sys
from pathlib import Path
import numpy as np
out, sha, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
summ = sorted((out / "npe_summaries").glob("tract_*.npz"))
noise = sorted((out / "crop_noise").glob("tract_*.npz"))
assert len(summ) == n and len(noise) == n, (len(summ), len(noise))
assert [p.name for p in summ] == [p.name for p in noise]
for p in summ:
    d = np.load(p)
    assert str(d["checkpoint_sha256"]) == sha, p
    assert d["mean"].shape == (108, 108, 12), p
    assert all(np.isfinite(d[k]).all() for k in ("mean", "log_sd", "truth")), p
for p in noise:
    d = np.load(p)
    assert d["noise_image"].shape == (27, 27, 6), p
print(f"phase A: {n} summary files from checkpoint {sha[:12]}, {n} noise files")
EOF
log "phase A outputs checked"

# --- Phase B
log "build_mosaic_summaries"
"$PY" -m images_to_maps.dc2.two_stage.build_mosaic_summaries > "$LOGS/build_mosaic_summaries.log" 2>&1

log "check_mosaic_truth"
"$PY" -m images_to_maps.dc2.two_stage.check_mosaic_truth "+native_dirs=[$OUT/npe_summaries]" \
    > "$LOGS/check_mosaic_truth.log" 2>&1
"$PY" - "$OUT/check_mosaic_truth.json" "$MIN_R_TRUTH" "$MAX_PSI_DIFF_DEG" "$N_TRACTS" <<'EOF' || fail "truth gate"
import json, sys
import numpy as np
rep, min_r, max_dpsi = json.load(open(sys.argv[1])), float(sys.argv[2]), float(sys.argv[3])
n_tracts = int(sys.argv[4])
r_area = min(min(x["r_area"]) for x in rep["native"])
r_close = np.nanmin(np.concatenate([x["r_close"] for x in rep["native"]]))
dpsi = max(abs(p - s["psi_deg"]) for s in rep["shear"] for p in s["phi_deg"])
print(f"truth gate: {len(rep['native'])} tracts; r_area min {r_area:.4f}; r_close min {r_close:.4f}; "
      f"max |phi - psi| {dpsi:.2f} deg")
assert len(rep["native"]) == n_tracts and r_area >= min_r and r_close >= min_r and dpsi <= max_dpsi
EOF
log "truth gate passed"

log "check_npe_summaries (report only)"
if ! "$PY" -m images_to_maps.dc2.two_stage.check_npe_summaries > "$LOGS/check_npe_summaries.log" 2>&1; then
    log "WARNING: check_npe_summaries failed (see its log); continuing"
fi

log "build_bad_tiles"
"$PY" -m images_to_maps.dc2.two_stage.build_bad_tiles > "$LOGS/build_bad_tiles.log" 2>&1
"$PY" - "$OUT" "$MAX_BAD_FRACTION" <<'EOF' || fail "bad-tile fraction"
import sys
from pathlib import Path
import numpy as np
out, max_frac = Path(sys.argv[1]), float(sys.argv[2])
region = np.load(out / "mosaic_geometry.npz")["region"]
d = np.load(out / "mosaic_bad_tiles.npz")
bad = d["bad"]
fl_sd, fl_noise = d["native_flag_sd"], d["native_flag_noise"]
print(f"bad tiles: {int(bad.sum())} on the mosaic; native tiles flagged by SD {int(fl_sd.sum())}, "
      f"by noise {int(fl_noise.sum())}")
ok = True
for name, code in (("train", 0), ("val", 1), ("test", 2)):
    n, b = int((region == code).sum()), int((bad & (region == code)).sum())
    print(f"  {name}: {b} of {n} ({b / n:.2%})")
    ok &= b / n <= max_frac
assert ok
EOF
log "bad tiles built"

log "check_field_flow_data"
"$PY" -m images_to_maps.dc2.two_stage.check_field_flow_data $FF_COMMON > "$LOGS/check_field_flow_data.log" 2>&1
log "phase B done"

# --- Phase C
PIDS=()
USED=""
for spec in "${FF_RUNS[@]}"; do
    name=${spec%%|*}
    extra=${spec#*|}
    [[ ! -e images_to_maps/results/dc2/two_stage/field_flow/$name ]] || fail "run folder $name exists"
    g=$(pick_gpu "$USED")
    USED="$USED $g"
    log "stage 2 run $name on GPU $g ($FF_COMMON $extra)"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$g nohup "$PY" -m images_to_maps.dc2.train --config-name config_train_field_flow \
        $FF_COMMON $extra train.trainer.logger.version="$name" > "$LOGS/field_flow_$name.out" 2>&1 &
    PIDS+=($!)
    sleep 120  # let it take its GPU before the next pick
done
status=0
for p in "${PIDS[@]}"; do wait "$p" || status=1; done
for spec in "${FF_RUNS[@]}"; do
    name=${spec%%|*}
    log "$name: $(ls images_to_maps/results/dc2/two_stage/field_flow/$name/checkpoints 2>/dev/null | tr '\n' ' ')"
done
(( status == 0 )) || fail "a stage-2 run exited with an error"
log "phase C done"
date '+%F %T' > "$OUT/after_npe.DONE"
